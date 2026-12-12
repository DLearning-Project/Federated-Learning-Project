import { useState } from 'react';
import { useModuleState } from '../../../app/AppStateContext';
import { Card } from '../../../components/Card';
import { Details } from '../../../components/Details';
import { ALPHAS } from '../engine/datasets';
import { CLASSES, DEVICES, TOPOLOGIES, TOPOLOGY_IDS, type DeviceClass, type TopologyId } from '../engine/devices';
import { KEEP_OPTIONS, PRECISIONS, type Precision } from '../engine/matrix';
import { BASE_CONFIG, matchingPreset, PRESETS } from '../engine/presets';
import { configNotices, type TwinConfig } from '../engine/simulate';
import { useLevel } from '../levels';
import { useSimulation, useTwinConfig } from '../state';
import { CostAccuracyPanel, failuresByClass, NetworkPanel, ParticipationPanel, StatsRow } from '../viz/Explorer';
import { Notices } from '../viz/Notices';
import { Term } from '../viz/Term';

/**
 * Intermediate (Apply & Analyze): one exploration screen. Pick a scenario, then change one thing in the
 * control column and watch the fleet, who contributed, and cost and accuracy respond beside it.
 */
export function IntermediateView() {
  const [, setLevel] = useLevel();
  const [config, setConfig] = useTwinConfig();
  const [guess, setGuess] = useModuleState<{ key: string; cls: DeviceClass | 'none' } | null>('dt.guess', null);
  const result = useSimulation(config);
  const active = matchingPreset(config);
  const key = JSON.stringify(config);
  const guessed = guess && guess.key === key ? guess.cls : null;
  const fails = failuresByClass(result);
  const worst = CLASSES.reduce<DeviceClass | 'none'>((w, c) => (fails[c] > (w === 'none' ? 0 : fails[w]) ? c : w), 'none');
  const set = (patch: Partial<TwinConfig>) => setConfig((c) => ({ ...c, ...patch }));
  const [view, setView] = useState<'contributed' | 'cost'>('contributed');
  const t = result.totals;

  return (
    <div className="dt-bench-page">
      <section className="dt-bench-section" aria-labelledby="dt-int-scn">
        <h2 id="dt-int-scn">Pick a scenario</h2>
        <div className="dt-presets" role="group" aria-label="Scenario presets">
          {PRESETS.map((p) => (
            <button key={p.id} type="button" className="dt-preset" aria-pressed={active?.id === p.id} onClick={() => setConfig(p.config)}>
              <strong>{p.title}</strong>
              <span className="small muted">{p.story}</span>
            </button>
          ))}
        </div>
        <div className="dt-bench-note">
          {active ? (
            <p className="small">
              <strong>What to look for: {active.title}.</strong> {active.watch}
            </p>
          ) : (
            <p className="small">
              <strong>Your own setup.</strong> It no longer matches a preset.{' '}
              <button type="button" className="btn btn-secondary dt-inline-btn" onClick={() => setConfig(BASE_CONFIG)}>
                Back to the starter fleet
              </button>
            </p>
          )}
          <Details summary="Predict, then check">
            <p className="small">Which device class will miss the deadline or run out of memory most often?</p>
            <fieldset className="dt-choices">
              <legend className="visually-hidden">Your prediction</legend>
              {([...CLASSES, 'none'] as const).map((c) => (
                <label key={c} className="quiz-option">
                  <input type="radio" name="dt-guess" checked={guessed === c} onChange={() => setGuess({ key, cls: c })} />
                  <span>{c === 'none' ? 'No class: everyone is fine' : DEVICES[c].label}</span>
                </label>
              ))}
            </fieldset>
            {guessed && (
              <p role="status" className="small">
                <strong>{guessed === worst ? 'Matches the simulation.' : 'Different from the simulation.'}</strong>{' '}
                {worst === 'none' ? 'No client missed the deadline or ran out of memory here.' : `${DEVICES[worst].label} had the most failures (${fails[worst]} client-rounds).`}
              </p>
            )}
            {guess && !guessed && <p className="small muted">You changed the setup after predicting. Make a new prediction for this one.</p>}
          </Details>
        </div>
      </section>

      <div className="dt-bench">
        <div className="dt-bench-controls">
          <Card title="Try a change" subtitle="One thing at a time. Compare the numbers before and after.">
            <p className="dt-readout" role="status" aria-label="Live result">
              <span>
                <strong>{Math.round(t.participation * 100)}%</strong> contributing
              </span>
              <span>
                <strong>{(t.timeS / Math.max(1, config.rounds)).toFixed(0)} s</strong> per round
              </span>
              <span>
                <strong>{result.projection.accuracyAtHorizon.toFixed(1)}%</strong> accuracy
              </span>
            </p>
            <div className="dt-stack">
              <label>
                <span className="field-label">Topology</span>
                <select className="input" value={config.topology} onChange={(e) => set({ topology: e.target.value as TopologyId })}>
                  {TOPOLOGY_IDS.map((t2) => (
                    <option key={t2} value={t2}>
                      {TOPOLOGIES[t2].label}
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
              <label>
                <span className="field-label">Data across devices</span>
                <select className="input" value={config.alpha} onChange={(e) => set({ alpha: Number(e.target.value) })}>
                  {ALPHAS.map((a) => (
                    <option key={a.value} value={a.value}>
                      {a.label}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <p className="small muted">
              A <Term id="straggler" /> that misses the <Term id="deadline" /> is left out of the round, which lowers <Term id="participation" />. A smaller <Term id="updateSize" /> helps slow links, and the <Term id="topology" /> decides how much of the traffic reaches the server.
            </p>
          </Card>
        </div>

        <div className="dt-bench-main">
          <p className="small dt-scenario">
            <strong>Scenario:</strong> {active ? active.title : 'Your own setup'} · {result.clients.length} devices
          </p>
          <StatsRow config={config} result={result} keys={['part', 'time', 'energy', 'size', 'traffic', 'acc']} />
          <Notices notices={configNotices(config, result)} />
          <NetworkPanel config={config} result={result} matrixTabLabel="Connection map" matrixTitle="Communication links (who can talk to whom)" />
          <div className="dt-explorer">
            <div className="segmented" role="group" aria-label="Evidence views">
              <button type="button" aria-pressed={view === 'contributed'} onClick={() => setView('contributed')}>
                Round outcomes
              </button>
              <button type="button" aria-pressed={view === 'cost'} onClick={() => setView('cost')}>
                Cost and accuracy
              </button>
            </div>
            <p className="small muted dt-bench-hint">
              {view === 'contributed'
                ? 'Missing rows shrink the stacked update U from round to round.'
                : 'Cost per round is only half the story. What each round costs, and what all those rounds buy: cheap rounds are only useful if the model still learns.'}
            </p>
            {view === 'contributed' ? (
                <ParticipationPanel
                  config={config}
                  result={result}
                  title="Round-by-round participation & update shape"
                  subtitle="Each cell is one device in one round—select a cell to inspect its training time, energy, and samples."
                />
              ) : <CostAccuracyPanel config={config} result={result} />}
          </div>
        </div>
      </div>

      <div className="dt-stepper-foot">
        <button type="button" className="btn btn-secondary" onClick={() => setLevel('beginner')}>
          ← Back to Beginner
        </button>
        <button type="button" className="btn btn-primary" onClick={() => setLevel('advanced')}>
          Continue to Advanced →
        </button>
      </div>
    </div>
  );
}
