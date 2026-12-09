import { useEffect, useState } from 'react';
import { useLevel } from '../levels';
import { Card, Section } from '../../../components/Card';
import { StatGrid } from '../../../components/Results';
import { CLASSES, DEVICES, TOPOLOGIES, TOPOLOGY_IDS, type DeviceClass, type TopologyId } from '../engine/devices';
import { fmtBytes, KEEP_OPTIONS, PRECISIONS, type Precision } from '../engine/matrix';
import { PRESETS } from '../engine/presets';
import type { SimResult, TwinConfig } from '../engine/simulate';
import { useModuleState } from '../../../app/AppStateContext';
import { useSimulation, useTwinConfig } from '../state';
import { MatrixView, type Selection } from '../viz/MatrixView';
import { RoundCharts } from '../viz/RoundCharts';
import { TopologyGraph } from '../viz/TopologyGraph';

/** Late-or-failed counts per device class, used for predictions and prompts. */
export function failuresByClass(result: SimResult): Record<DeviceClass, number> {
  const out: Record<DeviceClass, number> = { rtx: 0, agx: 0, nano: 0 };
  result.rounds.forEach((r) => r.cells.forEach((c, i) => c.status !== 'ok' && c.status !== 'offline' && (out[result.clients[i].cls] += 1)));
  return out;
}

export function StatsRow({ config, result }: { config: TwinConfig; result: SimResult }) {
  const t = result.totals;
  return (
    <StatGrid
      stats={[
        { label: 'Clients contributing', value: `${Math.round(t.participation * 100)}%`, note: 'average per round' },
        { label: 'Round time', value: `${(t.timeS / Math.max(1, config.rounds)).toFixed(0)} s`, note: `deadline ${config.limits.deadlineS} s` },
        { label: 'Energy per round', value: `${(t.energyWh / Math.max(1, config.rounds)).toFixed(1)} Wh` },
        { label: 'Update size', value: fmtBytes(result.updateBytes), note: 'per client' },
        { label: 'Traffic into server', value: `${(t.serverMB / Math.max(1, config.rounds)).toFixed(0)} MB`, note: 'per round' },
      ]}
    />
  );
}

/** Topology graph, per-round charts and the interactive matrix, sharing one selected round. */
export function TwinExplorer({ config, result }: { config: TwinConfig; result: SimResult }) {
  const [sel, setSel] = useModuleState<Selection>('dt.sel', { client: 0, round: 1 });
  const safe: Selection = { client: Math.min(sel.client, Math.max(0, result.clients.length - 1)), round: Math.min(sel.round, Math.max(1, result.rounds.length)) };
  const [playing, setPlaying] = useState(false);
  useEffect(() => {
    if (!playing) return undefined;
    const id = window.setInterval(() => setSel((s) => ({ ...s, round: s.round >= config.rounds ? 1 : s.round + 1 })), 900);
    return () => window.clearInterval(id);
  }, [playing, config.rounds, setSel]);

  return (
    <>
      <Card title="Fleet and topology" subtitle={`Round ${safe.round} of ${config.rounds}`}>
        <div className="dt-controls">
          <label className="dt-grow">
            <span className="field-label">Round</span>
            <input type="range" min={1} max={config.rounds} value={safe.round} onChange={(e) => setSel({ ...safe, round: Number(e.target.value) })} aria-valuetext={`Round ${safe.round}`} />
          </label>
          <button type="button" className="btn btn-secondary" onClick={() => setPlaying((p) => !p)}>
            {playing ? 'Pause' : 'Play rounds'}
          </button>
        </div>
        <TopologyGraph config={config} result={result} round={safe.round} />
      </Card>
      <Card title="Across rounds" subtitle="Select a bar to jump to that round.">
        <RoundCharts config={config} result={result} round={safe.round} onSelect={(r) => setSel({ ...safe, round: r })} />
      </Card>
      <Card title="Interactive matrix: who contributed, and what shape their update has" subtitle="Each cell is one client in one round.">
        <MatrixView config={config} result={result} selected={safe} onSelect={setSel} />
      </Card>
    </>
  );
}

/** Intermediate (Apply & Analyze): ready-made scenarios to run, change a little, and explain. */
export function IntermediateView() {
  const [, setLevel] = useLevel();
  const [config, setConfig] = useTwinConfig();
  const [presetId, setPresetId] = useModuleState<string>('dt.preset', 'mixed');
  const [guess, setGuess] = useModuleState<DeviceClass | 'none' | null>('dt.guess', null);
  const result = useSimulation(config);
  const preset = PRESETS.find((p) => p.id === presetId) ?? PRESETS[1];
  const fails = failuresByClass(result);
  const worst = CLASSES.reduce<DeviceClass | 'none'>((w, c) => (fails[c] > (w === 'none' ? 0 : fails[w]) ? c : w), 'none');

  const pick = (id: string) => {
    const p = PRESETS.find((x) => x.id === id);
    if (!p) return;
    setPresetId(id);
    setConfig(p.config);
    setGuess(null);
  };
  const set = (patch: Partial<TwinConfig>) => setConfig((c) => ({ ...c, ...patch }));

  return (
    <>
      <Section title="1. Choose a scenario" intro="Each preset is a fleet and a set of limits. Read what to look for, then run it.">
        <div className="dt-presets" role="group" aria-label="Scenario presets">
          {PRESETS.map((p) => (
            <button key={p.id} type="button" className="dt-preset" aria-pressed={p.id === presetId} onClick={() => pick(p.id)}>
              <strong>{p.title}</strong>
              <span className="small muted">{p.story}</span>
            </button>
          ))}
        </div>
        <Card variant="inset" title={preset.title}>
          <p>
            <strong>What to look for:</strong> {preset.watch}
          </p>
        </Card>
      </Section>

      <Section title="2. Predict, then check" intro="Which device class do you expect to miss the deadline or run out of memory most often?">
        <Card>
          <fieldset className="dt-choices">
            <legend className="field-label">Your prediction</legend>
            {([...CLASSES, 'none'] as const).map((c) => (
              <label key={c} className="quiz-option">
                <input type="radio" name="dt-guess" checked={guess === c} onChange={() => setGuess(c)} />
                <span>{c === 'none' ? 'No class: everyone is fine' : DEVICES[c].label}</span>
              </label>
            ))}
          </fieldset>
          {guess && (
            <p role="status" className="small">
              <strong>{guess === worst ? 'Matches the simulation.' : 'Different from the simulation.'}</strong>{' '}
              {worst === 'none' ? 'No client missed the deadline or ran out of memory in this scenario.' : `${DEVICES[worst].label} had the most failures (${fails[worst]} client-rounds).`} Open the matrix below to see exactly where.
            </p>
          )}
        </Card>
      </Section>

      <Section title="3. Change one thing at a time" intro="Small changes, immediate consequences. Compare the numbers before and after.">
        <Card>
          <div className="dt-controls">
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
            <label>
              <span className="field-label">Precision</span>
              <select className="input" value={config.precision} onChange={(e) => set({ precision: e.target.value as Precision })}>
                {PRECISIONS.map((p) => (
                  <option key={p} value={p}>
                    {p}
                  </option>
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
          <StatsRow config={config} result={result} />
        </Card>
      </Section>

      <Section title="4. Inspect the evidence" intro="The same twin, three views: the network, the rounds, and the update matrix itself.">
        <TwinExplorer config={config} result={result} />
      </Section>

      <div className="btn-row">
        <button type="button" className="btn btn-secondary" onClick={() => setLevel('beginner')}>
          ← Back to Beginner
        </button>
        <button type="button" className="btn btn-primary" onClick={() => setLevel('advanced')}>
          Continue to Advanced →
        </button>
      </div>
    </>
  );
}
