import { useCallback, useMemo } from 'react';
import { useModuleState } from '../../app/AppStateContext';
import { CLASSES, type DeviceClass, type TopologyId } from './engine/devices';
import type { DatasetId } from './engine/datasets';
import { fmtBytes } from './engine/matrix';
import { BASE_CONFIG } from './engine/presets';
import { simulate, totalClients, type SimResult, type TwinConfig } from './engine/simulate';

/**
 * The configured fleet and topology, kept under one key so every level shows the same twin and
 * the other pathways can read it (see `useDigitalTwinHandoff`).
 */
const CONFIG_KEY = 'dt.config';
const BASELINE_KEY = 'dt.baseline';

export function useTwinConfig(): [TwinConfig, (next: TwinConfig | ((c: TwinConfig) => TwinConfig)) => void] {
  return useModuleState<TwinConfig>(CONFIG_KEY, BASE_CONFIG);
}

export function useBaseline(): [TwinConfig, (c: TwinConfig) => void] {
  const [b, setB] = useModuleState<TwinConfig>(BASELINE_KEY, BASE_CONFIG);
  return [b, useCallback((c) => setB(c), [setB])];
}

export function useSimulation(config: TwinConfig): SimResult {
  return useMemo(() => simulate(config), [config]);
}

/**
 * What the CNN and LoRA pathways need to know about the fleet the learner configured.
 * Use `useDigitalTwinHandoff()` from any page inside <AppStateProvider>.
 */
export interface DigiTwinHandoff {
  fleet: Record<DeviceClass, number>;
  clients: number;
  topology: TopologyId;
  model: { id: string; precision: string; keepFraction: number };
  roundSettings: { localEpochs: number; rounds: number; deadlineS: number };
  limits: { bandwidthCapMbps: number | null; memoryCapGb: number | null; powerCapW: number | null };
  data: { dataset: DatasetId; alpha: number; targetAccuracy: number };
  derived: {
    updateBytes: number;
    meanParticipation: number;
    meanRoundS: number;
    slowestClass: DeviceClass | null;
    /** Simulated accuracy after 100 rounds at this participation (not a real training result). */
    projectedAccuracy: number;
    /** Simulated time to reach the target accuracy, or null if the data cannot reach it. */
    timeToTargetS: number | null;
  };
}

export function toHandoff(config: TwinConfig, result: SimResult): DigiTwinHandoff {
  const sums = Object.fromEntries(CLASSES.map((c) => [c, 0])) as Record<DeviceClass, number>;
  result.rounds.forEach((r) => r.cells.forEach((c, i) => (sums[result.clients[i].cls] += c.totalS)));
  const present = CLASSES.filter((c) => config.counts[c] > 0);
  const slowestClass = present.length ? present.reduce((a, b) => (sums[b] / config.counts[b] > sums[a] / config.counts[a] ? b : a)) : null;
  return {
    fleet: config.counts,
    clients: totalClients(config.counts),
    topology: config.topology,
    model: { id: config.modelId, precision: config.precision, keepFraction: config.keep },
    roundSettings: { localEpochs: config.localEpochs, rounds: config.rounds, deadlineS: config.limits.deadlineS },
    limits: { bandwidthCapMbps: config.limits.bandwidthCapMbps, memoryCapGb: config.limits.memoryCapGb, powerCapW: config.limits.powerCapW },
    data: { dataset: config.dataset, alpha: config.alpha, targetAccuracy: config.targetAcc },
    derived: {
      updateBytes: result.updateBytes,
      meanParticipation: result.totals.participation,
      meanRoundS: result.rounds.length ? result.totals.timeS / result.rounds.length : 0,
      slowestClass,
      projectedAccuracy: result.projection.accuracyAtHorizon,
      timeToTargetS: result.projection.timeToTargetS,
    },
  };
}

export function useDigitalTwinHandoff(): DigiTwinHandoff {
  const [config] = useTwinConfig();
  const result = useSimulation(config);
  return useMemo(() => toHandoff(config, result), [config, result]);
}

/**
 * One readable line about the learner's fleet, for the CNN and LoRA pages, e.g.
 * "12 devices (4 RTX · 4 AGX · 4 Nano) · Star · 2.5 MB updates · 94% participation".
 */
export function handoffSummary(h: DigiTwinHandoff): string {
  const mix = `${h.fleet.rtx} RTX · ${h.fleet.agx} AGX · ${h.fleet.nano} Nano`;
  return `${h.clients} devices (${mix}) · ${h.topology === 'hierarchical' ? 'Tree' : h.topology[0].toUpperCase() + h.topology.slice(1)} · ${fmtBytes(h.derived.updateBytes)} updates · ${Math.round(h.derived.meanParticipation * 100)}% participation`;
}

/** Draws a new set of random dropouts and slow rounds without changing the scenario. */
export const newSeed = (): number => Math.floor(Math.random() * 1_000_000_000) + 1;
