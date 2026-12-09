import { useLevel } from '../levels';
import { useModuleState } from '../../../app/AppStateContext';
import { Card, Section } from '../../../components/Card';
import { CLASSES, DEVICES, TOPOLOGIES, TOPOLOGY_IDS, type DeviceClass, type TopologyId } from '../engine/devices';
import { fmtBytes, KEEP_OPTIONS, MODELS, PRECISIONS, type Precision } from '../engine/matrix';
import { BASE_CONFIG } from '../engine/presets';
import { clampCounts, totalClients, type SimResult, type TwinConfig } from '../engine/simulate';
import { useBaseline, useSimulation, useTwinConfig } from '../state';
import { FleetBuilder } from '../viz/FleetBuilder';
import { StatsRow, TwinExplorer } from './IntermediateView';

const BW = [null, 5, 20, 100, 500];
const MEM = [null, 2, 4, 8, 16];
const PWR = [null, 6, 8, 12, 20, 40];
const label = (v: number | null, unit: string) => (v === null ? 'No cap' : `${v} ${unit}`);

interface Metric {
  name: string;
  value: (r: SimResult, c: TwinConfig) => number;
  fmt: (v: number) => string;
  better: 'higher' | 'lower';
}

const METRICS: Metric[] = [
  { name: 'Clients contributing', value: (r) => r.totals.participation * 100, fmt: (v) => `${v.toFixed(0)}%`, better: 'higher' },
  { name: 'Useful rounds (data-weighted)', value: (r) => r.totals.effectiveRounds, fmt: (v) => v.toFixed(1), better: 'higher' },
  { name: 'Mean round time', value: (r, c) => r.totals.timeS / Math.max(1, c.rounds), fmt: (v) => `${v.toFixed(0)} s`, better: 'lower' },
  { name: 'Energy per round', value: (r, c) => r.totals.energyWh / Math.max(1, c.rounds), fmt: (v) => `${v.toFixed(1)} Wh`, better: 'lower' },
  { name: 'Traffic into server, per round', value: (r, c) => r.totals.serverMB / Math.max(1, c.rounds), fmt: (v) => `${v.toFixed(0)} MB`, better: 'lower' },
  { name: 'Update size', value: (r) => r.updateBytes, fmt: (v) => fmtBytes(v), better: 'lower' },
];

function verdict(m: Metric, a: number, b: number): string {
  if (Math.abs(a - b) < Math.max(1e-9, Math.abs(a) * 0.01)) return 'same';
  return (b > a) === (m.better === 'higher') ? 'better' : 'worse';
}

/** Which settings differ from the baseline, in words. */
export function differences(base: TwinConfig, cur: TwinConfig): string[] {
  const d: string[] = [];
  CLASSES.forEach((k) => base.counts[k] !== cur.counts[k] && d.push(`${DEVICES[k].label}: ${base.counts[k]} → ${cur.counts[k]}`));
  if (base.topology !== cur.topology) d.push(`Topology: ${TOPOLOGIES[base.topology].label} → ${TOPOLOGIES[cur.topology].label}`);
  if (base.modelId !== cur.modelId) d.push(`Model: ${base.modelId} → ${cur.modelId}`);
  if (base.precision !== cur.precision) d.push(`Precision: ${base.precision} → ${cur.precision}`);
  if (base.keep !== cur.keep) d.push(`Values kept: ${base.keep * 100}% → ${cur.keep * 100}%`);
  if (base.localEpochs !== cur.localEpochs) d.push(`Local epochs: ${base.localEpochs} → ${cur.localEpochs}`);
  if (base.rounds !== cur.rounds) d.push(`Rounds: ${base.rounds} → ${cur.rounds}`);
  const L = ['bandwidthCapMbps', 'memoryCapGb', 'powerCapW', 'deadlineS'] as const;
  L.forEach((k) => base.limits[k] !== cur.limits[k] && d.push(`${k}: ${base.limits[k] ?? 'none'} → ${cur.limits[k] ?? 'none'}`));
  return d;
}

/** Mean seconds spent training and sending per class, over clients that actually ran. */
function timeSplit(result: SimResult) {
  const acc = Object.fromEntries(CLASSES.map((c) => [c, { train: 0, comm: 0, n: 0 }])) as Record<DeviceClass, { train: number; comm: number; n: number }>;
  result.rounds.forEach((r) =>
    r.cells.forEach((c, i) => {
      if (c.status === 'ok' || c.status === 'late') {
        const a = acc[result.clients[i].cls];
        a.train += c.trainS;
        a.comm += c.commS;
        a.n += 1;
      }
    }),
  );
  return CLASSES.filter((c) => acc[c].n > 0).map((c) => ({ cls: c, train: acc[c].train / acc[c].n, comm: acc[c].comm / acc[c].n }));
}

/** Advanced (Evaluate & Create): build a variation, compare with a baseline, and justify the trade-off. */
export function AdvancedView() {
  const [, setLevel] = useLevel();
  const [config, setConfig] = useTwinConfig();
  const [baseline, setBaseline] = useBaseline();
  const [note, setNote] = useModuleState<string>('dt.note', '');
  const result = useSimulation(config);
  const baseResult = useSimulation(baseline);
  const set = (patch: Partial<TwinConfig>) => setConfig((c) => ({ ...c, ...patch }));
  const setLimit = (patch: Partial<TwinConfig['limits']>) => setConfig((c) => ({ ...c, limits: { ...c.limits, ...patch } }));
  const diffs = differences(baseline, config);
  const split = timeSplit(result);
  const lateOrOom = result.totals.causes.late + result.totals.causes.oom;
  const part = result.totals.participation;
  const energyNow = result.totals.energyWh / Math.max(1, config.rounds);
  const energyBase = baseResult.totals.energyWh / Math.max(1, baseline.rounds);
  const goalA = part >= 0.9;
  const goalB = energyNow <= energyBase * 0.8;

  return (
    <>
      <Section title="Design challenge" intro="Your task: make the baseline cheaper to run without breaking it, then defend your choice with the evidence.">
        <Card variant="inset">
          <ul className="prose" aria-label="Challenge goals">
            <li>
              {goalA ? '✓' : '✗'} At least 90% of clients contribute on average (now {Math.round(part * 100)}%).
            </li>
            <li>
              {goalB ? '✓' : '✗'} Energy per round is at least 20% below the baseline’s ({energyNow.toFixed(1)} Wh vs {energyBase.toFixed(1)} Wh; target {(energyBase * 0.8).toFixed(1)} Wh).
            </li>
          </ul>
          <p className="small muted">The checkmarks are text, not just colour. Fewer epochs, a smaller fleet or a smaller update can save energy, but each may cost participation. Which goal breaks first?</p>
        </Card>
      </Section>

      <Section title="1. Build your variation" intro="Everything below is stored in the twin, so the same fleet follows you into the other pathways.">
        <div className="grid-2" style={{ alignItems: 'start' }}>
          <Card title="Client mix">
            <FleetBuilder counts={config.counts} onChange={(counts) => set({ counts: clampCounts(counts) })} />
            <label>
              <span className="field-label">Topology</span>
              <select className="input" value={config.topology} onChange={(e) => set({ topology: e.target.value as TopologyId })}>
                {TOPOLOGY_IDS.map((t) => (
                  <option key={t} value={t}>
                    {TOPOLOGIES[t].label}
                  </option>
                ))}
              </select>
            </label>
          </Card>
          <Card title="Model and update">
            <div className="dt-controls">
              <label>
                <span className="field-label">Model</span>
                <select className="input" value={config.modelId} onChange={(e) => set({ modelId: e.target.value })}>
                  {MODELS.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.label}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                <span className="field-label">Precision</span>
                <select className="input" value={config.precision} onChange={(e) => set({ precision: e.target.value as Precision })}>
                  {PRECISIONS.map((p) => (
                    <option key={p}>{p}</option>
                  ))}
                </select>
              </label>
              <label>
                <span className="field-label">Values kept</span>
                <select className="input" value={config.keep} onChange={(e) => set({ keep: Number(e.target.value) })}>
                  {KEEP_OPTIONS.map((k) => (
                    <option key={k} value={k}>
                      {Math.round(k * 100)}%
                    </option>
                  ))}
                </select>
              </label>
            </div>
          </Card>
          <Card title="Hardware limits">
            <div className="dt-controls">
              <label>
                <span className="field-label">Bandwidth cap</span>
                <select className="input" value={String(config.limits.bandwidthCapMbps)} onChange={(e) => setLimit({ bandwidthCapMbps: e.target.value === 'null' ? null : Number(e.target.value) })}>
                  {BW.map((v) => (
                    <option key={String(v)} value={String(v)}>
                      {label(v, 'Mbps')}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                <span className="field-label">Memory cap</span>
                <select className="input" value={String(config.limits.memoryCapGb)} onChange={(e) => setLimit({ memoryCapGb: e.target.value === 'null' ? null : Number(e.target.value) })}>
                  {MEM.map((v) => (
                    <option key={String(v)} value={String(v)}>
                      {label(v, 'GB')}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                <span className="field-label">Power cap</span>
                <select className="input" value={String(config.limits.powerCapW)} onChange={(e) => setLimit({ powerCapW: e.target.value === 'null' ? null : Number(e.target.value) })}>
                  {PWR.map((v) => (
                    <option key={String(v)} value={String(v)}>
                      {label(v, 'W')}
                    </option>
                  ))}
                </select>
              </label>
            </div>
          </Card>
          <Card title="Round settings">
            <label>
              <span className="field-label">Local epochs: {config.localEpochs}</span>
              <input type="range" min={1} max={10} value={config.localEpochs} onChange={(e) => set({ localEpochs: Number(e.target.value) })} />
            </label>
            <label>
              <span className="field-label">Rounds: {config.rounds}</span>
              <input type="range" min={3} max={12} value={config.rounds} onChange={(e) => set({ rounds: Number(e.target.value) })} />
            </label>
            <label>
              <span className="field-label">Deadline per round: {config.limits.deadlineS} s</span>
              <input type="range" min={30} max={600} step={10} value={config.limits.deadlineS} onChange={(e) => setLimit({ deadlineS: Number(e.target.value) })} />
            </label>
          </Card>
        </div>
        {totalClients(config.counts) === 0 && <p role="alert">Add at least one device to simulate a round.</p>}
      </Section>

      <Section title="2. Compare with the baseline" intro="The baseline is a snapshot you can replace. Judge each change by what it cost and what it bought.">
        <Card>
          <div className="btn-row">
            <button type="button" className="btn btn-secondary" onClick={() => setBaseline(config)}>
              Use current setup as baseline
            </button>
            <button type="button" className="btn btn-secondary" onClick={() => setConfig(baseline)}>
              Reset to baseline
            </button>
            <button type="button" className="btn btn-ghost" onClick={() => { setBaseline(BASE_CONFIG); setConfig(BASE_CONFIG); }}>
              Restore defaults
            </button>
          </div>
          <div className="dt-grid-wrap">
            <table className="dt-table">
              <thead>
                <tr>
                  <th scope="col">Metric</th>
                  <th scope="col">Baseline</th>
                  <th scope="col">Yours</th>
                  <th scope="col">Verdict</th>
                </tr>
              </thead>
              <tbody>
                {METRICS.map((m) => {
                  const a = m.value(baseResult, baseline);
                  const b = m.value(result, config);
                  return (
                    <tr key={m.name}>
                      <th scope="row">{m.name}</th>
                      <td>{m.fmt(a)}</td>
                      <td>{m.fmt(b)}</td>
                      <td>{verdict(m, a, b)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p className="small">
            <strong>What you changed:</strong> {diffs.length ? diffs.join('; ') : 'nothing yet.'}
          </p>
        </Card>
      </Section>

      <Section title="3. Evaluate: reason from the evidence">
        <div className="grid-2" style={{ alignItems: 'start' }}>
          <Card title="Where the time goes" subtitle="Mean seconds per client-round">
            <table className="dt-table">
              <thead>
                <tr>
                  <th scope="col">Device</th>
                  <th scope="col">Training</th>
                  <th scope="col">Sending</th>
                  <th scope="col">Bigger share</th>
                </tr>
              </thead>
              <tbody>
                {split.map((s) => (
                  <tr key={s.cls}>
                    <th scope="row">{DEVICES[s.cls].label}</th>
                    <td>{s.train.toFixed(0)} s</td>
                    <td>{s.comm.toFixed(1)} s</td>
                    <td>{s.train >= s.comm ? 'computation' : 'communication'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Card>
          <Card title="Guided questions">
            <ol className="prose">
              <li>{diffs.length ? `You changed ${diffs.length} thing${diffs.length > 1 ? 's' : ''}. Which one explains most of the difference in the table, and how do you know?` : 'Change one setting, then explain how the table moved.'}</li>
              <li>{lateOrOom > 0 ? `${lateOrOom} client-rounds were late or out of memory. Using “Where the time goes”, is the fix more compute, a smaller update, or a longer deadline?` : 'Nobody was late. Could you now save energy or traffic without losing participation?'}</li>
              <li>Your gain on one metric usually costs another. Name the trade-off in this variation and say who would accept it.</li>
            </ol>
            <label>
              <span className="field-label">Your reasoning (kept while you stay on the site)</span>
              <textarea className="input dt-note" rows={5} value={note} onChange={(e) => setNote(e.target.value)} placeholder="I changed … because the evidence shows …" />
            </label>
          </Card>
        </div>
      </Section>

      <Section title="4. Inspect the run">
        <StatsRow config={config} result={result} />
        <TwinExplorer config={config} result={result} />
      </Section>

      <div className="btn-row">
        <button type="button" className="btn btn-secondary" onClick={() => setLevel('intermediate')}>
          ← Back to Intermediate
        </button>
      </div>
    </>
  );
}
