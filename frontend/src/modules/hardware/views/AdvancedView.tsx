import { useMemo } from 'react';
import { useLevel } from '../levels';
import { useModuleState } from '../../../app/AppStateContext';
import { Card } from '../../../components/Card';
import { Details } from '../../../components/Details';
import { ALPHAS, DATASET_IDS, DATASETS, TARGETS, type DatasetId } from '../engine/datasets';
import { CONCEPTS } from '../engine/lessons';
import { Term } from '../viz/Term';
import { CLASSES, DEVICES, TOPOLOGIES, TOPOLOGY_IDS, type DeviceClass, type TopologyId } from '../engine/devices';
import { fmtBytes, KEEP_OPTIONS, MODELS, PRECISIONS, type Precision } from '../engine/matrix';
import { BASE_CONFIG } from '../engine/presets';
import { clampCounts, configNotices, type SimResult, type TwinConfig } from '../engine/simulate';
import { Notices } from '../viz/Notices';
import { AccuracyCurve } from '../viz/RoundCharts';
import { useBaseline, useSimulation, useTwinConfig } from '../state';
import { FleetBuilder } from '../viz/FleetBuilder';
import { ExplorerTabs, fmtDuration, StatsRow } from '../viz/Explorer';

const BW = [null, 5, 20, 100, 500];
const MEM = [null, 2, 4, 8, 16];
const PWR = [null, 6, 8, 12, 20, 40];
const label = (v: number | null, unit: string) => (v === null ? 'No cap' : `${v} ${unit}`);

interface Metric {
  name: string;
  value: (r: SimResult, c: TwinConfig) => number | null;
  fmt: (v: number | null) => string;
  better: 'higher' | 'lower';
  group: 'Cost' | 'Utility';
}

const METRICS: Metric[] = [
  { group: 'Cost', name: 'Clients contributing', value: (r) => r.totals.participation * 100, fmt: (v) => `${(v ?? 0).toFixed(0)}%`, better: 'higher' },
  { group: 'Cost', name: 'Mean round time', value: (r, c) => r.totals.timeS / Math.max(1, c.rounds), fmt: (v) => `${(v ?? 0).toFixed(0)} s`, better: 'lower' },
  { group: 'Cost', name: 'Energy per round', value: (r, c) => r.totals.energyWh / Math.max(1, c.rounds), fmt: (v) => `${(v ?? 0).toFixed(1)} Wh`, better: 'lower' },
  { group: 'Cost', name: 'Traffic into server, per round', value: (r, c) => r.totals.serverMB / Math.max(1, c.rounds), fmt: (v) => `${(v ?? 0).toFixed(0)} MB`, better: 'lower' },
  { group: 'Cost', name: 'Update size', value: (r) => r.updateBytes, fmt: (v) => fmtBytes(v ?? 0), better: 'lower' },
  { group: 'Utility', name: 'Projected accuracy (100 rounds)', value: (r) => r.projection.accuracyAtHorizon, fmt: (v) => `${(v ?? 0).toFixed(1)}%`, better: 'higher' },
  { group: 'Utility', name: 'Time to reach the target', value: (r) => r.projection.timeToTargetS, fmt: (v) => (v === null ? 'not reachable' : fmtDuration(v)), better: 'lower' },
  { group: 'Utility', name: 'Energy to reach the target', value: (r) => r.projection.energyToTargetWh, fmt: (v) => (v === null ? 'not reachable' : `${v.toFixed(0)} Wh`), better: 'lower' },
];

function verdict(m: Metric, a: number | null, b: number | null): string {
  const x = a ?? Infinity;
  const y = b ?? Infinity;
  if (x === y || (Number.isFinite(x) && Number.isFinite(y) && Math.abs(x - y) < Math.max(1e-9, Math.abs(x) * 0.01))) return 'same';
  return (y > x) === (m.better === 'higher') ? 'better' : 'worse';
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
  const L = { bandwidthCapMbps: 'Bandwidth cap (Mbps)', memoryCapGb: 'Memory cap (GB)', powerCapW: 'Power cap (W)', deadlineS: 'Deadline (s)' } as const;
  (Object.keys(L) as (keyof typeof L)[]).forEach((k) => base.limits[k] !== cur.limits[k] && d.push(`${L[k]}: ${base.limits[k] ?? 'none'} → ${cur.limits[k] ?? 'none'}`));
  if (base.dataset !== cur.dataset) d.push(`Task: ${DATASETS[base.dataset].label} → ${DATASETS[cur.dataset].label}`);
  if (base.alpha !== cur.alpha) d.push(`Data α: ${base.alpha} → ${cur.alpha}`);
  if (base.targetAcc !== cur.targetAcc) d.push(`Target accuracy: ${base.targetAcc}% → ${cur.targetAcc}%`);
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

/**
 * Advanced (Evaluate & Create): one trade-off workbench. Controls sit beside the result, the baseline
 * comparison and the evaluation, so a change and its cost against accuracy are on screen together.
 */
export function AdvancedView() {
  const [, setLevel] = useLevel();
  const [config, setConfig] = useTwinConfig();
  const [baseline, setBaseline] = useBaseline();
  const [note, setNote] = useModuleState<string>('dt.note', '');
  const [tab, setTab] = useModuleState<'compare' | 'evaluate' | 'inspect'>('dt.adv.tab', 'compare');
  const result = useSimulation(config);
  // The baseline is compared at the same target accuracy as your setup, so time/energy-to-target are like-for-like.
  const baseAtTarget = useMemo(() => ({ ...baseline, targetAcc: config.targetAcc }), [baseline, config.targetAcc]);
  const baseResult = useSimulation(baseAtTarget);
  const set = (patch: Partial<TwinConfig>) => setConfig((c) => ({ ...c, ...patch }));
  const setLimit = (patch: Partial<TwinConfig['limits']>) => setConfig((c) => ({ ...c, limits: { ...c.limits, ...patch } }));
  const diffs = differences(baseAtTarget, config);
  const split = timeSplit(result);
  const lateOrOom = result.totals.causes.late + result.totals.causes.oom;
  const part = result.totals.participation;
  const e2t = result.projection.energyToTargetWh;
  const e2tBase = baseResult.projection.energyToTargetWh;
  const goalA = part >= 0.9;
  const goalB = e2t !== null && e2tBase !== null && e2t <= e2tBase * 0.8;

  const selectCap = (value: number | null, options: (number | null)[], unit: string, onChange: (v: number | null) => void, name: string) => (
    <label>
      <span className="field-label">{name}</span>
      <select className="input" value={String(value)} onChange={(e) => onChange(e.target.value === 'null' ? null : Number(e.target.value))}>
        {options.map((v) => (
          <option key={String(v)} value={String(v)}>
            {label(v, unit)}
          </option>
        ))}
      </select>
    </label>
  );

  const tabs = [
    ['compare', 'Compare with baseline'],
    ['evaluate', 'Evaluate the trade-off'],
    ['inspect', 'Inspect the run'],
  ] as const;

  return (
    <div className="dt-bench-page">
      <p className="muted dt-bench-lead">Make the baseline cheaper to run without breaking it or hurting what it learns. Change a setting on the left and read its cost and accuracy on the right. Everything here is stored in the twin, so the same fleet follows you into the other pathways.</p>
      <div className="dt-bench dt-bench-adv">
        <div className="dt-bench-controls" role="group" aria-label="Parameters">
          <Card title="Parameters" subtitle="Open a group, change one thing, read the result.">
            <div className="dt-accordion">
            <Details summary="Fleet and topology" defaultOpen>
              <div className="dt-stack">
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
</div>
            </Details>
            <Details summary="Model and update" defaultOpen>
  <div className="dt-stack">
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
</Details>
            <Details summary="Hardware limits">
  <div className="dt-stack">
    {selectCap(config.limits.bandwidthCapMbps, BW, 'Mbps', (v) => setLimit({ bandwidthCapMbps: v }), 'Bandwidth cap')}
    {selectCap(config.limits.memoryCapGb, MEM, 'GB', (v) => setLimit({ memoryCapGb: v }), 'Memory cap')}
    {selectCap(config.limits.powerCapW, PWR, 'W', (v) => setLimit({ powerCapW: v }), 'Power cap')}
    <label>
      <span className="field-label">
        <Term id="deadline">Deadline</Term> per round: {config.limits.deadlineS} s
      </span>
      <input type="range" min={30} max={600} step={10} value={config.limits.deadlineS} onChange={(e) => setLimit({ deadlineS: Number(e.target.value) })} />
    </label>
  </div>
</Details>
            <Details summary="Training and data">
  <div className="dt-stack">
    <label>
      <span className="field-label">Local epochs: {config.localEpochs}</span>
      <input type="range" min={1} max={10} value={config.localEpochs} onChange={(e) => set({ localEpochs: Number(e.target.value) })} />
    </label>
    <label>
      <span className="field-label">Rounds simulated: {config.rounds}</span>
      <input type="range" min={3} max={12} value={config.rounds} onChange={(e) => set({ rounds: Number(e.target.value) })} />
    </label>
    <label>
      <span className="field-label">Task (for the accuracy projection)</span>
      <select className="input" value={config.dataset} onChange={(e) => set({ dataset: e.target.value as DatasetId })}>
        {DATASET_IDS.map((d) => (
          <option key={d} value={d}>
            {DATASETS[d].label}: {DATASETS[d].full}
          </option>
        ))}
      </select>
    </label>
    <label>
      <span className="field-label">
        <Term id="noniid">Data across devices</Term>
      </span>
      <select className="input" value={config.alpha} onChange={(e) => set({ alpha: Number(e.target.value) })}>
        {ALPHAS.map((a) => (
          <option key={a.value} value={a.value}>
            {a.label}
          </option>
        ))}
      </select>
    </label>
    <label>
      <span className="field-label">Target accuracy</span>
      <select className="input" value={config.targetAcc} onChange={(e) => set({ targetAcc: Number(e.target.value) })}>
        {TARGETS.map((t) => (
          <option key={t} value={t}>
            {t}%
          </option>
        ))}
      </select>
    </label>
  </div>
</Details>
            </div>
          </Card>
        </div>

        <div className="dt-bench-main">
          <Card title="Your result" subtitle="The challenge">
            <ul className="prose" aria-label="Challenge goals">
              <li>
                {goalA ? '✓' : '✗'} At least 90% of clients contribute on average (now {Math.round(part * 100)}%).
              </li>
              <li>
                {goalB ? '✓' : '✗'} Energy to reach {config.targetAcc}% is 20% below the baseline’s (
                {e2t === null ? 'target not reachable' : `${e2t.toFixed(0)} Wh`} vs {e2tBase === null ? 'not reachable' : `${e2tBase.toFixed(0)} Wh; goal ${(e2tBase * 0.8).toFixed(0)} Wh`}).
              </li>
            </ul>
            <StatsRow config={config} result={result} keys={['part', 'time', 'energy', 'size', 'traffic', 'acc']} />
            <Notices notices={configNotices(config, result)} />
            <p className="small muted">
              The checkmarks are text, not just colour. Saving energy per round is easy; saving it <em>to reach the same accuracy</em> is not, because fewer epochs, fewer devices or a smaller update each slow learning. Which goal breaks first?
            </p>
            <div className="btn-row">
              <button type="button" className="btn btn-secondary" onClick={() => setBaseline(config)}>
                Use current setup as baseline
              </button>
              <button type="button" className="btn btn-secondary" onClick={() => setConfig(baseline)}>
                Reset to baseline
              </button>
              <button
                type="button"
                className="btn btn-ghost"
                onClick={() => {
                  setBaseline(BASE_CONFIG);
                  setConfig(BASE_CONFIG);
                }}
              >
                Restore defaults
              </button>
            </div>
            <p className="small">
              <strong>What you changed:</strong> {diffs.length ? diffs.join('; ') : 'nothing yet.'}
            </p>
          </Card>

          <div className="dt-explorer">
            <div className="segmented" role="group" aria-label="Workbench views">
              {tabs.map(([id, text]) => (
                <button key={id} type="button" aria-pressed={tab === id} onClick={() => setTab(id)}>
                  {text}
                </button>
              ))}
            </div>

            <p className="small muted dt-bench-hint">
              {tab === 'compare' && 'The baseline is a snapshot you can replace. Judge each change by what it cost (time, energy, traffic) and what it bought (accuracy).'}
              {tab === 'evaluate' && 'Reason from the evidence: where the time goes, what each change cost, and who would accept the trade-off.'}
              {tab === 'inspect' && 'Check your reasoning against the evidence: the network, who contributed each round, and cost against accuracy.'}
            </p>

            {tab === 'compare' && (
              <div className="dt-stack">
                <Card title="Baseline against yours">
                  <div className="dt-grid-wrap">
                    <table className="dt-table">
                      <thead>
                        <tr>
                          <th scope="col">Metric</th>
                          <th scope="col">Type</th>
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
                              <td>{m.group}</td>
                              <td>{m.fmt(a)}</td>
                              <td>{m.fmt(b)}</td>
                              <td>{verdict(m, a, b)}</td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </Card>
                <Card title="Accuracy: baseline (dashed) and yours" subtitle={`Target ${config.targetAcc}%`}>
                  <AccuracyCurve result={result} baseline={baseResult} />
                </Card>
              </div>
            )}

            {tab === 'evaluate' && (
              <>
                <div className="dt-stack">
                  <Card title="Where the time goes" subtitle="Mean seconds per client-round">
                    <div className="dt-grid-wrap">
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
                    </div>
                  </Card>
                  <Card title="Guided questions">
                    <ol className="prose">
                      <li>{diffs.length ? `You changed ${diffs.length} thing${diffs.length > 1 ? 's' : ''}. Which one explains most of the difference in the comparison, and how do you know?` : 'Change one setting, then explain how the comparison moved.'}</li>
                      <li>{lateOrOom > 0 ? `${lateOrOom} client-rounds were late or out of memory. Using “Where the time goes”, is the fix more compute, a smaller update, or a longer deadline?` : 'Nobody was late. Could you now save energy or traffic without losing participation?'}</li>
                      <li>
                        Projected accuracy went from {baseResult.projection.accuracyAtHorizon.toFixed(1)}% to {result.projection.accuracyAtHorizon.toFixed(1)}%, and the time to reach {config.targetAcc}% from {baseResult.projection.timeToTargetS === null ? 'not reachable' : fmtDuration(baseResult.projection.timeToTargetS)} to {result.projection.timeToTargetS === null ? 'not reachable' : fmtDuration(result.projection.timeToTargetS)}. Was what you saved per round worth that?
                      </li>
                      <li>Your gain on one metric usually costs another. Name the trade-off in this variation and say who would accept it.</li>
                    </ol>
                    <label>
                      <span className="field-label">Your reasoning (kept while you stay on the site)</span>
                      <textarea className="input dt-note" rows={5} value={note} onChange={(e) => setNote(e.target.value)} placeholder="I changed … because the evidence shows …" />
                    </label>
                  </Card>
                </div>
                <Details summary="Formal definitions behind these views">
                  <dl className="dt-glossary">
                    {CONCEPTS.map((c) => (
                      <div key={c.id}>
                        <dt>{c.title}</dt>
                        <dd>{c.formal}</dd>
                      </div>
                    ))}
                  </dl>
                </Details>
              </>
            )}

            {tab === 'inspect' && (
              <ExplorerTabs config={config} result={result} baseline={baseResult} />
            )}
          </div>
        </div>
      </div>

      <div className="dt-stepper-foot">
        <button type="button" className="btn btn-secondary" onClick={() => setLevel('intermediate')}>
          ← Back to Intermediate
        </button>
      </div>
    </div>
  );
}
