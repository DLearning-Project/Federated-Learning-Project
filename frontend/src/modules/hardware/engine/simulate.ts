import { CLASSES, DEVICES, MAX_TOTAL, SERVER, LIMIT_PER_CLASS, type DeviceClass, type TopologyId } from './devices';
import { DATASETS, accuracyAfter, accuracyParams, compressionProgress, effectiveRoundsFor, epochProgress, partitionData, type AccuracyParams, type DatasetId } from './datasets';
import { aggregationWeights, fmtBytes, modelById, stackShape, updateBytes, type Precision } from './matrix';

/**
 * The simulation behind the digital twin: a seeded, deterministic model of federated rounds on a fleet.
 * Per client and round: train time + communication time (+ jitter), checked against memory, the round
 * deadline and the chance of being offline. Illustrative, not a measurement of real hardware.
 */
export interface Limits {
  /** Cap on every device's link (Mbps); null = use each device's own link. */
  bandwidthCapMbps: number | null;
  /** Memory available on every device (GB); null = each device's own memory. */
  memoryCapGb: number | null;
  /** Power cap on every device (W); devices above it are throttled. null = no cap. */
  powerCapW: number | null;
  /** The server waits at most this long for a client in each round (s). */
  deadlineS: number;
}

export interface TwinConfig {
  counts: Record<DeviceClass, number>;
  topology: TopologyId;
  modelId: string;
  precision: Precision;
  keep: number;
  localEpochs: number;
  rounds: number;
  limits: Limits;
  /** Benchmark task used for the accuracy projection. */
  dataset: DatasetId;
  /** Dirichlet α: how unevenly classes are spread over devices (low = very uneven). */
  alpha: number;
  /** Accuracy (%) to reach in the projection. */
  targetAcc: number;
  seed: number;
}

export type Status = 'ok' | 'late' | 'oom' | 'offline';
export const STATUS_TEXT: Record<Status, { glyph: string; label: string }> = {
  ok: { glyph: '✓', label: 'Trained and on time' },
  late: { glyph: 'L', label: 'Late: missed the deadline' },
  oom: { glyph: 'M', label: 'Out of memory: cannot train this model' },
  offline: { glyph: '✕', label: 'Offline this round' },
};

export interface Client {
  id: string;
  cls: DeviceClass;
  index: number;
  /** Local samples n_k; sets the FedAvg weight. */
  nk: number;
  /** Samples per class and the class mix (for the non-IID view). */
  classCounts: number[];
  classMix: number[];
  skew: number;
}

export interface CellResult {
  status: Status;
  trainS: number;
  commS: number;
  totalS: number;
  energyWh: number;
  trafficMB: number;
  /** Part of that traffic that crosses the link into the central server (0 when decentralized). */
  serverMB: number;
}

export interface RoundResult {
  round: number;
  cells: CellResult[];
  participants: number;
  roundS: number;
  serverS: number;
  energyWh: number;
  trafficMB: number;
  serverMB: number;
  /** FedAvg weights of the participating clients, indexed like `clients` (0 for non-participants). */
  weights: number[];
}

export interface SimTotals {
  timeS: number;
  energyWh: number;
  trafficMB: number;
  serverMB: number;
  /** Mean share of clients that contributed an update per round (0–1). */
  participation: number;
  /** Sum over rounds of the data share that took part: a rough measure of useful work. */
  effectiveRounds: number;
  causes: Record<Status, number>;
}

/** Simulated look past the few rounds shown: what the same setup would reach after HORIZON rounds. */
export const HORIZON = 100;

export interface Projection {
  params: AccuracyParams;
  /** Data-weighted progress per round: participation × epoch effect × compression effect. */
  progressPerRound: number;
  accuracyAtHorizon: number;
  /** Accuracy after 0 … HORIZON rounds. */
  curve: number[];
  target: number;
  roundsToTarget: number | null;
  timeToTargetS: number | null;
  energyToTargetWh: number | null;
  meanSkew: number;
}

export interface SimResult {
  clients: Client[];
  rounds: RoundResult[];
  updateBytes: number;
  totals: SimTotals;
  projection: Projection;
}

export const totalClients = (c: Record<DeviceClass, number>): number => CLASSES.reduce((s, k) => s + c[k], 0);

/** Clamp the counts to the per-class and total limits. */
export function clampCounts(counts: Record<DeviceClass, number>): Record<DeviceClass, number> {
  const out = { ...counts };
  let total = 0;
  for (const k of CLASSES) {
    out[k] = Math.max(0, Math.min(LIMIT_PER_CLASS, Math.round(out[k])));
    out[k] = Math.min(out[k], MAX_TOTAL - total);
    total += out[k];
  }
  return out;
}

/** Deterministic pseudo-random number in [0, 1) from a seed and a few integers. */
export function rand(seed: number, ...keys: number[]): number {
  let h = seed >>> 0;
  for (const k of keys) {
    h = Math.imul(h ^ k, 2654435761) >>> 0;
    h ^= h >>> 15;
  }
  h = Math.imul(h, 2246822519) >>> 0;
  h ^= h >>> 13;
  return (h >>> 0) / 4294967296;
}

export function buildClients(config: TwinConfig): Client[] {
  const counts = clampCounts(config.counts);
  const base: { id: string; cls: DeviceClass; index: number }[] = [];
  CLASSES.forEach((cls) => {
    for (let i = 1; i <= counts[cls]; i++) base.push({ id: `${cls}-${i}`, cls, index: base.length });
  });
  const { rows } = partitionData(config.dataset, config.alpha, base);
  return base.map((c, i) => ({ ...c, nk: rows[i].samples, classCounts: rows[i].counts, classMix: rows[i].p, skew: rows[i].skew }));
}

/**
 * How many times the update size a client moves per round, by topology.
 * Star: one upload + one download. Ring: 2(N−1)/N. Mesh: N−1 peers. Tree: Jetsons talk to their desktop;
 * each desktop also relays one merged update up and down, plus its share of the Jetsons' traffic.
 */
export function commFactor(topology: TopologyId, cls: DeviceClass, n: number, counts: Record<DeviceClass, number>): number {
  const edge = counts.rtx;
  if (topology === 'hierarchical' && edge > 0) {
    if (cls !== 'rtx') return 2;
    const children = (counts.agx + counts.nano) / edge;
    return 2 + 2 * children;
  }
  if (topology === 'ring') return n > 1 ? (2 * (n - 1)) / n : 0;
  if (topology === 'mesh') return Math.max(0, n - 1);
  return 2;
}

/** Local training time scales with how much data a device holds, relative to an even split over REFERENCE_FLEET devices. */
export const REFERENCE_FLEET = 12;
export const dataFactor = (c: Client, config: TwinConfig): number => c.nk / (DATASETS[config.dataset].train / REFERENCE_FLEET);

export function simulate(config: TwinConfig): SimResult {
  const clients = buildClients(config);
  const counts = clampCounts(config.counts);
  const model = modelById(config.modelId);
  const bytes = updateBytes(model, config);
  const n = clients.length;
  const { limits } = config;
  const rounds: RoundResult[] = [];
  const causes: Record<Status, number> = { ok: 0, late: 0, oom: 0, offline: 0 };

  for (let r = 1; r <= config.rounds; r++) {
    const cells: CellResult[] = clients.map((c) => {
      const d = DEVICES[c.cls];
      const jitter = 0.9 + 0.2 * rand(config.seed, 2, r, c.index);
      const mem = limits.memoryCapGb ?? d.memGb;
      const bw = Math.min(d.linkMbps, limits.bandwidthCapMbps ?? Infinity);
      const power = limits.powerCapW !== null ? Math.min(d.trainPowerW, Math.max(3, limits.powerCapW)) : d.trainPowerW;
      const throttle = d.trainPowerW / power;
      const trainS = model.epochSecRtx * d.slowdown * config.localEpochs * throttle * jitter * dataFactor(c, config);
      const factor = commFactor(config.topology, c.cls, n, counts);
      const commS = (factor * bytes * 8) / (bw * 1e6);
      const totalS = trainS + commS;
      const energyWh = (power * trainS + d.radioPowerW * commS) / 3600;
      const trafficMB = (factor * bytes) / 1e6;
      const serverMB = serverShare(config.topology, c.cls, factor, counts, bytes);
      const zero = { trainS: 0, commS: 0, totalS: 0, energyWh: 0, trafficMB: 0, serverMB: 0 };
      if (rand(config.seed, 3, r, c.index) < d.offlineP) return { status: 'offline', ...zero };
      if (mem < model.trainMemGb) return { status: 'oom', ...zero };
      return { status: totalS > limits.deadlineS ? 'late' : 'ok', trainS, commS, totalS, energyWh, trafficMB, serverMB };
    });

    const okIdx = cells.map((c, i) => (c.status === 'ok' ? i : -1)).filter((i) => i >= 0);
    const anyLate = cells.some((c) => c.status === 'late');
    const slowestOk = okIdx.reduce((m, i) => Math.max(m, cells[i].totalS), 0);
    const serverS = TOPOLOGY_CENTRAL.has(config.topology) ? (SERVER.baseMs + SERVER.perClientMs * okIdx.length) / 1000 : 0;
    const roundS = (anyLate || okIdx.length === 0 ? limits.deadlineS : slowestOk) + serverS;
    const w = aggregationWeights(okIdx.map((i) => clients[i].nk));
    const weights = clients.map(() => 0);
    okIdx.forEach((ci, k) => (weights[ci] = w[k]));
    cells.forEach((c) => (causes[c.status] += 1));
    rounds.push({
      round: r,
      cells,
      participants: okIdx.length,
      roundS,
      serverS,
      energyWh: cells.reduce((s, c) => s + c.energyWh, 0),
      trafficMB: cells.reduce((s, c) => s + c.trafficMB, 0),
      serverMB: cells.reduce((s, c) => s + c.serverMB, 0),
      weights,
    });
  }

  const allNk = clients.reduce((s, c) => s + c.nk, 0) || 1;
  const totals: SimTotals = {
    timeS: rounds.reduce((s, x) => s + x.roundS, 0),
    energyWh: rounds.reduce((s, x) => s + x.energyWh, 0),
    trafficMB: rounds.reduce((s, x) => s + x.trafficMB, 0),
    serverMB: rounds.reduce((s, x) => s + x.serverMB, 0),
    participation: n && rounds.length ? rounds.reduce((s, x) => s + x.participants / n, 0) / rounds.length : 0,
    effectiveRounds: rounds.reduce((s, x) => s + x.weights.reduce((a, wk, i) => a + (wk > 0 ? clients[i].nk : 0), 0) / allNk, 0),
    causes,
  };
  const rounds_n = Math.max(1, rounds.length);
  const params = accuracyParams(config.dataset, config.alpha);
  const progressPerRound = (totals.effectiveRounds / rounds_n) * epochProgress(config.localEpochs) * compressionProgress(config.precision, config.keep);
  const need = effectiveRoundsFor(params, config.targetAcc);
  const roundsToTarget = need === null || progressPerRound <= 0 ? null : need / progressPerRound;
  const projection: Projection = {
    params,
    progressPerRound,
    accuracyAtHorizon: accuracyAfter(params, progressPerRound * HORIZON),
    curve: Array.from({ length: HORIZON + 1 }, (_, r) => accuracyAfter(params, progressPerRound * r)),
    target: config.targetAcc,
    roundsToTarget,
    timeToTargetS: roundsToTarget === null ? null : roundsToTarget * (totals.timeS / rounds_n),
    energyToTargetWh: roundsToTarget === null ? null : roundsToTarget * (totals.energyWh / rounds_n),
    meanSkew: clients.length ? clients.reduce((a, c) => a + c.skew, 0) / clients.length : 0,
  };
  return { clients, rounds, updateBytes: bytes, totals, projection };
}

export interface Notice {
  id: string;
  tone: 'info' | 'warning';
  title: string;
  text: string;
}

/** Plain-language warnings about setups that behave in surprising ways or cannot work as chosen. */
export function configNotices(config: TwinConfig, result: SimResult): Notice[] {
  const n = result.clients.length;
  const counts = clampCounts(config.counts);
  const out: Notice[] = [];
  if (n === 0) {
    out.push({ id: 'empty', tone: 'warning', title: 'No devices in the fleet', text: 'Add at least one device to simulate a round. Nothing below can be shown for an empty fleet.' });
    return out;
  }
  if (config.topology === 'hierarchical' && counts.rtx === 0) {
    out.push({ id: 'tree-fallback', tone: 'warning', title: 'Tree is running as a Star', text: 'The Tree needs RTX Desktops to act as edge aggregators. With none in the fleet, every device sends straight to the server, exactly as in a Star. Add an RTX Desktop to see the Tree.' });
  }
  if ((config.topology === 'ring' || config.topology === 'mesh') && n === 1) {
    out.push({ id: 'alone', tone: 'info', title: 'One device has nobody to exchange with', text: 'A ring or mesh needs at least two devices. With one, nothing is sent and every round is just local training.' });
  }
  if (config.topology === 'mesh' && n >= 10) {
    out.push({ id: 'mesh-traffic', tone: 'warning', title: 'Full mesh sends a lot of data', text: `Each of the ${n} devices sends ${n - 1} copies of a ${fmtBytes(result.updateBytes)} update every round, about ${((commFactor('mesh', 'rtx', n, counts) * result.updateBytes) / 1e6).toFixed(0)} MB per device. Try a Ring or Tree, or make the update smaller.` });
  }
  if (result.totals.participation === 0) {
    out.push({ id: 'nobody', tone: 'warning', title: 'No update reached the server in any round', text: 'Every device was late, out of memory or offline, so the global model never changes. Raise the deadline, shrink the update, or relax the limits.' });
  }
  return out;
}

/** MB a client sends over the link into the central server. The tree relays one merged update per desktop. */
function serverShare(topology: TopologyId, cls: DeviceClass, factor: number, counts: Record<DeviceClass, number>, bytes: number): number {
  if (topology === 'star') return (factor * bytes) / 1e6;
  if (topology === 'hierarchical') return counts.rtx > 0 ? (cls === 'rtx' ? (2 * bytes) / 1e6 : 0) : (factor * bytes) / 1e6;
  return 0;
}

const TOPOLOGY_CENTRAL = new Set<TopologyId>(['star', 'hierarchical']);

/** Shape of the stacked update U for one round, for the matrix view. */
export function roundStack(config: TwinConfig, round: RoundResult): [number, number] {
  return stackShape(round.participants, modelById(config.modelId), config);
}
