import { useModuleState } from '../../../app/AppStateContext';
import { formatInt, formatNumber } from '../../../components/format';
import { ApiErrorState, LoadingState, StatusMessage } from '../../../components/StatusMessage';
import type { ActionState } from '../../../hooks/useApiAction';
import { LevelFooter, LevelIntro } from '../levels';
import { PANN_DEFAULT, sameSettings } from '../presets';
import { SpectrogramPanel, useSpectrogramResult, useSpectrogramSettings } from '../SpectrogramExplorer';
import { ConfusionMatrix } from '../shared/charts';
import { DevButton } from '../shared/DeveloperView';
import { conceptDev, experimentsDev, spectrogramDev } from '../shared/devContent';
import { CurvesChart, RecallTable, ResultsTable, StationCurves } from '../shared/ExperimentComparison';
import { mib, shortLabel } from '../shared/experiments';
import { Callout, LearningCard, Provenance, Takeaway } from '../shared/Learning';
import type { Experiment, ExperimentsResponse, ExperimentsResult, LearningLevel, SpectrogramResponse } from '../types';

/* ---------- A1: Custom spectrogram lab ---------- */

function SpecCompare({ base, custom }: { base?: SpectrogramResponse; custom?: SpectrogramResponse }) {
  if (!base || !custom) return null;
  const row = (r: SpectrogramResponse) => ({
    size: `${r.results.mel_bins} × ${formatInt(r.results.frames)}`,
    cells: r.results.mel_bins * r.results.frames,
    freq: `${formatNumber(r.inputs.sample_rate_hz / r.inputs.n_fft, 1)} Hz`,
    time: `${formatNumber((r.inputs.n_fft / r.inputs.sample_rate_hz) * 1000, 0)} ms window, ${formatNumber(r.results.frame_seconds * 1000, 0)} ms hop`,
    range: `${formatInt(r.inputs.fmin_hz)}–${formatInt(r.inputs.fmax_hz)} Hz`,
    ms: `${formatNumber(r.results.timings.total_ms, 0)} ms`,
    empty: r.results.empty_mel_filters,
  });
  const b = row(base);
  const c = row(custom);
  const lines: [string, string, string][] = [
    ['Model input (bands × frames)', b.size, c.size],
    ['Input size vs. default', '100%', `${((c.cells / b.cells) * 100).toFixed(0)}%`],
    ['Frequency step', b.freq, c.freq],
    ['Time resolution', b.time, c.time],
    ['Frequency range', b.range, c.range],
    ['Empty Mel bands', String(b.empty), String(c.empty)],
    ['Server time (this request)', b.ms, c.ms],
  ];
  return (
    <div className="table-scroll">
      <table className="result-table">
        <thead>
          <tr>
            <th scope="col">Property</th>
            <th scope="col" className="num">
              PANN default
            </th>
            <th scope="col" className="num">
              Your design
            </th>
          </tr>
        </thead>
        <tbody>
          {lines.map(([k, x, y]) => (
            <tr key={k}>
              <th scope="row">{k}</th>
              <td className="num">{x}</td>
              <td className="num">
                <strong>{y}</strong>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function SpectrogramLab() {
  const [settings, setSettings] = useSpectrogramSettings('ac.spec.labSettings');
  const base = useSpectrogramResult('ac.spec.baseline');
  const custom = useSpectrogramResult('ac.spec.lab');
  const [why, setWhy] = useModuleState<string>('ac.a1.why', '');
  return (
    <>
      <Callout title="Design challenge">Design a spectrogram that makes persistent low-frequency engine tones easier to see than the PANN default does.</Callout>
      <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-5)' }}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-3)' }}>
          <h4>Baseline: PANN default</h4>
          <SpectrogramPanel variant="baseline" settingsKey="ac.spec.baselineSettings" resultKey="ac.spec.baseline" />
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-3)', paddingTop: 'var(--space-5)', borderTop: '1px solid var(--color-border)' }}>
          <h4>Your design</h4>
          <SpectrogramPanel variant="full" settingsKey="ac.spec.labSettings" resultKey="ac.spec.lab" />
        </div>
      </div>
      <SpecCompare base={base} custom={custom} />
      <div className="field">
        <label className="field-label" htmlFor="ac-a1-why">
          Explain your design
        </label>
        <span className="field-hint">Why these parameters? What became more visible? What did you lose? How would your choice change the model's input size and compute?</span>
        <textarea id="ac-a1-why" className="ac-textarea" value={why} onChange={(e) => setWhy(e.target.value)} placeholder="I chose…" />
      </div>
      <div className="btn-row">
        <button type="button" className="btn btn-secondary" disabled={sameSettings(settings, PANN_DEFAULT)} onClick={() => setSettings(PANN_DEFAULT)}>
          Reset my design
        </button>
      </div>
      <StatusMessage tone="warning" title="A picture is not a trained model">
        Every measured model on this site used the PANN default input. A design that looks clearer to you may or may not help the CNN; finding out would take retraining and a new test, which this page does not do.
      </StatusMessage>
    </>
  );
}

/* ---------- A2–A4: Experiment Lab ---------- */

type Method = 'centralized' | 'fedavg';
interface Config {
  method: Method;
  partition: 'iid' | 'day';
  epochs: 1 | 3;
  baseline: string;
}
type Expect = 'higher' | 'similar' | 'lower';
interface Prediction {
  configKey: string;
  accuracy: Expect;
  converge: Expect;
  hardest: string;
  reasoning: string;
}
interface LabRecord {
  at: string;
  experiment: string;
  baseline: string;
  prediction: Prediction;
  measured: { exp: number | null; base: number | null; diff: number | null; verdict: Expect | null };
  evaluation: Record<string, string>;
}

const TOLERANCE = 0.01; // test ROC-AUC difference treated as "similar"

function experimentFor(data: ExperimentsResult, c: Config): Experiment | undefined {
  if (c.method === 'centralized') return data.experiments.find((e) => e.method === 'centralized');
  return data.experiments.find((e) => e.partition === c.partition && e.local_epochs === c.epochs);
}

function verdict(diff: number | null): Expect | null {
  if (diff === null) return null;
  return Math.abs(diff) <= TOLERANCE ? 'similar' : diff > 0 ? 'higher' : 'lower';
}

const EXPECT_LABEL: Record<Expect, string> = { higher: 'Higher', similar: 'Similar', lower: 'Lower' };

function RadioRow({ name, value, onChange, labels }: { name: string; value: Expect | ''; onChange: (v: Expect) => void; labels: Record<Expect, string> }) {
  return (
    <div className="segmented" role="radiogroup" aria-label={name}>
      {(Object.keys(labels) as Expect[]).map((k) => (
        <button key={k} type="button" role="radio" aria-checked={value === k} aria-pressed={value === k} onClick={() => onChange(k)}>
          {labels[k]}
        </button>
      ))}
    </div>
  );
}

const EVAL_QUESTIONS = [
  ['supported', 'Did the results support your prediction? Say which metric you used.'],
  ['evidence', 'What evidence supports your conclusion? Quote numbers from the charts or tables.'],
  ['why', 'Why might the differences have occurred?'],
  ['limits', 'What limits this experiment?'],
  ['next', 'What would you change in a future experiment?'],
] as const;

function ExperimentLab({ data }: { data: ExperimentsResult }) {
  const central = data.experiments.find((e) => e.method === 'centralized')?.id ?? data.experiments[0]?.id;
  const [config, setConfig] = useModuleState<Config>('ac.lab.config', { method: 'fedavg', partition: 'day', epochs: 1, baseline: central });
  const [step, setStep] = useModuleState<number>('ac.lab.step', 0);
  const [pred, setPred] = useModuleState<Partial<Prediction>>('ac.lab.pred', {});
  const [locked, setLocked] = useModuleState<Prediction | null>('ac.lab.locked', null);
  const [evaluation, setEvaluation] = useModuleState<Record<string, string>>('ac.lab.eval', {});
  const [history, setHistory] = useModuleState<LabRecord[]>('ac.lab.history', []);

  const exp = experimentFor(data, config);
  const base = data.experiments.find((e) => e.id === config.baseline);
  const configKey = `${exp?.id ?? 'none'}|${base?.id ?? 'none'}`;
  const stale = locked && locked.configKey !== configKey;
  const same = exp && base && exp.id === base.id;

  const update = (patch: Partial<Config>) => {
    setConfig((c) => ({ ...c, ...patch }));
    setStep(0);
  };

  const diff = exp?.test && base?.test ? exp.test.roc_auc - base.test.roc_auc : null;
  const v = verdict(diff);
  const passesToBest = (e: Experiment) => e.selected.passes;
  const conv: Expect | null = exp && base ? (passesToBest(exp) < passesToBest(base) ? 'higher' : passesToBest(exp) === passesToBest(base) ? 'similar' : 'lower') : null;

  const STEPS = ['1. Configure', '2. Predict', '3. Compare', '4. Evaluate'];
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-4)' }}>
      <ol className="ac-wizard" aria-label="Experiment Lab steps">
        {STEPS.map((s, i) => (
          <li key={s}>
            <button
              type="button"
              className={`btn ${step === i ? 'btn-primary' : 'btn-secondary'}`}
              aria-current={step === i ? 'step' : undefined}
              disabled={(i >= 2 && (!locked || !!stale)) || (i === 1 && (!exp || !!same))}
              onClick={() => setStep(i)}
            >
              {s}
            </button>
          </li>
        ))}
      </ol>

      {step === 0 && (
        <div className="form" style={{ maxWidth: '40rem' }}>
          <div className="field">
            <span className="field-label">Training method</span>
            <div className="segmented" role="group" aria-label="Training method">
              <button type="button" aria-pressed={config.method === 'fedavg'} onClick={() => update({ method: 'fedavg' })}>
                FedAvg (3 stations)
              </button>
              <button type="button" aria-pressed={config.method === 'centralized'} onClick={() => update({ method: 'centralized' })}>
                Centralized
              </button>
            </div>
          </div>
          {config.method === 'fedavg' && (
            <>
              <div className="field">
                <span className="field-label">Station data</span>
                <div className="segmented" role="group" aria-label="Station data">
                  <button type="button" aria-pressed={config.partition === 'iid'} onClick={() => update({ partition: 'iid' })}>
                    IID (random)
                  </button>
                  <button type="button" aria-pressed={config.partition === 'day'} onClick={() => update({ partition: 'day' })}>
                    By recording day (non-IID)
                  </button>
                </div>
              </div>
              <div className="field">
                <span className="field-label">Local epochs per round</span>
                <div className="segmented" role="group" aria-label="Local epochs per round">
                  {([1, 3] as const).map((n) => {
                    const rounds = data.experiments.find((e) => e.partition === config.partition && e.local_epochs === n)?.federated?.total_rounds;
                    return (
                      <button key={n} type="button" aria-pressed={config.epochs === n} onClick={() => update({ epochs: n })}>
                        {n} {rounds ? `(${rounds} rounds)` : '(not trained yet)'}
                      </button>
                    );
                  })}
                </div>
                <span className="field-hint">Both settings make about the same number of passes over the data; 3 local epochs means fewer rounds and less communication.</span>
              </div>
              <div className="field">
                <span className="field-label">Number of stations</span>
                <span className="small">3. Only 3-station runs were trained, so other counts aren't offered rather than guessed.</span>
              </div>
            </>
          )}
          <div className="field">
            <label className="field-label" htmlFor="ac-lab-base">
              Compare against
            </label>
            <select id="ac-lab-base" className="select" value={config.baseline} onChange={(e) => update({ baseline: e.target.value })}>
              {data.experiments.map((e) => (
                <option key={e.id} value={e.id}>
                  {shortLabel(e)}
                </option>
              ))}
            </select>
          </div>
          <p className="small">Model: PANN MobileNetV2 (AudioSet-pretrained), the same for every run.</p>
          {!exp && <StatusMessage tone="warning" title="Not trained (yet)">This combination has no measured run in the exported results, so there is nothing to compare. Pick another, or check back once training finishes.</StatusMessage>}
          {same && <StatusMessage tone="warning">Your experiment and the baseline are the same run. Choose a different baseline.</StatusMessage>}
          <div>
            <button type="button" className="btn btn-primary" disabled={!exp || !!same} onClick={() => setStep(1)}>
              Continue to prediction →
            </button>
          </div>
        </div>
      )}

      {step === 1 && exp && base && (
        <div className="form" style={{ maxWidth: '44rem' }}>
          <p>
            <strong>Your experiment:</strong> {shortLabel(exp)}. <strong>Baseline:</strong> {shortLabel(base)}.
          </p>
          <div className="field">
            <span className="field-label">Test ROC-AUC compared with the baseline</span>
            <RadioRow name="Expected test ROC-AUC" value={pred.accuracy ?? ''} onChange={(x) => setPred((p) => ({ ...p, accuracy: x }))} labels={EXPECT_LABEL} />
            <span className="field-hint">“Similar” means within ±{TOLERANCE} ROC-AUC. That is the rule used to check your prediction.</span>
          </div>
          <div className="field">
            <span className="field-label">Speed: will it reach its best validation score in fewer passes over the data?</span>
            <RadioRow name="Expected speed" value={pred.converge ?? ''} onChange={(x) => setPred((p) => ({ ...p, converge: x }))} labels={{ higher: 'Faster', similar: 'Same', lower: 'Slower' }} />
          </div>
          <div className="field">
            <label className="field-label" htmlFor="ac-lab-hard">
              Which vessel windows do you expect to be hardest to detect?
            </label>
            <select id="ac-lab-hard" className="select" value={pred.hardest ?? ''} onChange={(e) => setPred((p) => ({ ...p, hardest: e.target.value }))}>
              <option value="">Choose…</option>
              <option value="far">Far vessels</option>
              <option value="medium">Medium-distance vessels</option>
              <option value="near">Near vessels</option>
            </select>
          </div>
          <div className="field">
            <label className="field-label" htmlFor="ac-lab-why">
              Explain your reasoning
            </label>
            <textarea id="ac-lab-why" className="ac-textarea" value={pred.reasoning ?? ''} onChange={(e) => setPred((p) => ({ ...p, reasoning: e.target.value }))} placeholder="I expect this configuration to…" />
          </div>
          <div>
            <button
              type="button"
              className="btn btn-primary"
              disabled={!pred.accuracy || !pred.converge || !pred.hardest || (pred.reasoning ?? '').trim().length < 15}
              onClick={() => {
                setLocked({ configKey, accuracy: pred.accuracy!, converge: pred.converge!, hardest: pred.hardest!, reasoning: pred.reasoning! });
                setEvaluation({});
                setStep(2);
              }}
            >
              Lock my prediction and reveal the results
            </button>
          </div>
        </div>
      )}

      {step === 2 && exp && base && locked && !stale && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-4)' }}>
          <div className="grid-2">
            <Callout title="Your prediction">
              <p>
                Test ROC-AUC: <strong>{EXPECT_LABEL[locked.accuracy]}</strong> than {shortLabel(base)}. Speed: <strong>{{ higher: 'faster', similar: 'same', lower: 'slower' }[locked.converge]}</strong>. Hardest: <strong>{locked.hardest} vessels</strong>.
              </p>
              <p className="small">“{locked.reasoning}”</p>
            </Callout>
            <Callout title="Measured">
              {diff === null ? (
                <p>One of these runs has no test evaluation yet, so the accuracy prediction can't be checked.</p>
              ) : (
                <p>
                  Test ROC-AUC {exp.test!.roc_auc.toFixed(3)} vs {base.test!.roc_auc.toFixed(3)}: a difference of <strong>{diff >= 0 ? '+' : ''}{diff.toFixed(3)}</strong>, which counts as <strong>{EXPECT_LABEL[v!].toLowerCase()}</strong> under the ±{TOLERANCE} rule. Your prediction{' '}
                  {v === locked.accuracy ? 'matched' : 'did not match'}.
                </p>
              )}
              {conv && (
                <p>
                  Best validation score after {exp.selected.passes} vs {base.selected.passes} passes: {{ higher: 'faster', similar: 'the same', lower: 'slower' }[conv]}. Your prediction {conv === locked.converge ? 'matched' : 'did not match'}.
                </p>
              )}
              {exp.test_breakdown && (
                <p>
                  Lowest detection rate by distance:{' '}
                  <strong>
                    {[...exp.test_breakdown.vessel_recall_by_distance].filter((r) => r.group !== 'unknown').sort((a, b) => a.recall - b.recall)[0]?.group} vessels
                  </strong>
                  .
                </p>
              )}
            </Callout>
          </div>
          <CurvesChart exps={[base, exp]} metricKey="ac.lab.metric" />
          <ResultsTable exps={[base, exp]} />
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 'var(--space-5)' }}>
            {[base, exp].map((e) => (
              <ConfusionMatrix key={e.id} c={(e.test ?? e.val).confusion} title={`${shortLabel(e)} · ${e.test ? 'test' : 'validation'}`} />
            ))}
          </div>
          <RecallTable exps={[base, exp]} kind="distance" />
          {exp.federated && <StationCurves e={exp} />}
          {exp.federated && (
            <p className="small">
              Communication: {mib(exp.federated.bytes_total)} of model parameters over {exp.federated.total_rounds} rounds (3 stations, both directions).
            </p>
          )}
          <Provenance source="Measured training run" computation="Precomputed" />
          <div>
            <button type="button" className="btn btn-primary" onClick={() => setStep(3)}>
              Continue to evaluation →
            </button>
          </div>
        </div>
      )}

      {step === 3 && exp && base && locked && !stale && (
        <div className="form" style={{ maxWidth: '44rem' }}>
          {EVAL_QUESTIONS.map(([id, q]) => (
            <div className="field" key={id}>
              <label className="field-label" htmlFor={`ac-ev-${id}`}>
                {q}
              </label>
              <textarea id={`ac-ev-${id}`} className="ac-textarea" value={evaluation[id] ?? ''} onChange={(e) => setEvaluation((x) => ({ ...x, [id]: e.target.value }))} />
            </div>
          ))}
          <Callout title="Things worth considering">
            Each configuration was trained once (one seed), so differences smaller than about {TOLERANCE} may not repeat. Stations were simulated on one GPU (no network delays or dropouts). The test set comes from the same lake and season.
          </Callout>
          <div className="btn-row">
            <button
              type="button"
              className="btn btn-primary"
              disabled={EVAL_QUESTIONS.some(([id]) => (evaluation[id] ?? '').trim().length < 5)}
              onClick={() => {
                setHistory((h) => [
                  { at: new Date().toLocaleTimeString(), experiment: shortLabel(exp), baseline: shortLabel(base), prediction: locked, measured: { exp: exp.test?.roc_auc ?? null, base: base.test?.roc_auc ?? null, diff, verdict: v }, evaluation },
                  ...h,
                ]);
                setLocked(null);
                setPred({});
                setStep(0);
              }}
            >
              Save to my experiment log and start another
            </button>
          </div>
        </div>
      )}

      {stale && step >= 2 && <StatusMessage tone="warning">You changed the configuration. Make a new prediction for it first.</StatusMessage>}

      {history.length > 0 && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-2)' }}>
          <h4>Your experiment log</h4>
          <ul className="ac-history" style={{ listStyle: 'none', padding: 0, margin: 0, display: 'grid', gap: 'var(--space-2)' }}>
            {history.map((h, i) => (
              <li key={i} className="small">
                <strong>
                  {h.experiment} vs {h.baseline}
                </strong>{' '}
                <span className="muted">({h.at})</span>: predicted <strong>{EXPECT_LABEL[h.prediction.accuracy].toLowerCase()}</strong>, measured{' '}
                <strong>{h.measured.verdict ? EXPECT_LABEL[h.measured.verdict].toLowerCase() : 'n/a'}</strong>
                {h.measured.diff !== null && ` (${h.measured.diff >= 0 ? '+' : ''}${h.measured.diff.toFixed(3)} test ROC-AUC)`}. Conclusion: {h.evaluation.supported}
              </li>
            ))}
          </ul>
          <div>
            <button type="button" className="btn btn-ghost" onClick={() => download('experiment-log.json', JSON.stringify(history, null, 2))}>
              Download my log (JSON)
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

function download(name: string, text: string) {
  const url = URL.createObjectURL(new Blob([text], { type: 'application/json' }));
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  a.click();
  URL.revokeObjectURL(url);
}

/* ---------- A5: Deployment challenge ---------- */

interface Design {
  strategy: string;
  data: string;
  participation: string;
  aggregation: string;
  schedule: string;
  metrics: string[];
  justification: string;
  limitations: string;
}

const METRIC_OPTIONS = ['Accuracy', 'Balanced accuracy', 'ROC-AUC', 'Recall on vessels', 'False alarms per hour', 'F1 score', 'Bytes sent per round', 'Energy per round'];

const RUBRIC: { id: string; label: string; check: (d: Design) => boolean; hint: string }[] = [
  { id: 'constraints', label: 'Addresses limited bandwidth and compute', check: (d) => /bandwidth|byte|MB|communicat|round|compress|local epoch|energy|battery/i.test(d.schedule + d.justification), hint: 'Say how often stations send updates and roughly how much data that is (the measured model is about 18 MB per upload).' },
  { id: 'fl', label: 'Keeps raw audio local and explains what is shared', check: (d) => d.strategy.startsWith('fedavg') || /parameter|weight|update/i.test(d.justification), hint: 'Name what travels between stations and server, and what stays at each station.' },
  { id: 'metrics', label: 'Uses metrics that fit an imbalanced detection task', check: (d) => d.metrics.some((m) => m !== 'Accuracy'), hint: 'Accuracy alone hides errors on the smaller class; add recall, balanced accuracy, ROC-AUC or false alarms per hour.' },
  { id: 'noniid', label: 'Considers that stations hear different things (non-IID)', check: (d) => /non-?iid|different (vessel|data|condition)|skew|by day|heterogen/i.test(d.data + d.justification + d.limitations), hint: 'Your stations sit in different places. How will that affect the shared model, and how will you check?' },
  { id: 'tradeoffs', label: 'Acknowledges trade-offs and limitations', check: (d) => d.limitations.trim().length >= 40, hint: 'Name at least two limitations (privacy of updates, failures, single seed, labels…).' },
  { id: 'evidence', label: 'Uses evidence from the measured experiments', check: (d) => /\d\.\d{2}|ROC|IID|by-day|by day|centrali[sz]ed|local epoch|MiB|test/i.test(d.justification), hint: 'Quote a number or comparison from the Intermediate results or your Experiment Lab log.' },
];

function DeploymentChallenge() {
  const [d, setD] = useModuleState<Design>('ac.a5.design', { strategy: '', data: '', participation: '', aggregation: '', schedule: '', metrics: [], justification: '', limitations: '' });
  const [reviewed, setReviewed] = useModuleState<boolean>('ac.a5.reviewed', false);
  const set = (patch: Partial<Design>) => {
    setD((x) => ({ ...x, ...patch }));
    setReviewed(false);
  };
  const text = (id: keyof Design, label: string, hint?: string) => (
    <div className="field">
      <label className="field-label" htmlFor={`ac-d-${id}`}>
        {label}
      </label>
      {hint && <span className="field-hint">{hint}</span>}
      <textarea id={`ac-d-${id}`} className="ac-textarea" value={d[id] as string} onChange={(e) => set({ [id]: e.target.value } as Partial<Design>)} />
    </div>
  );
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-4)' }}>
      <Callout title="Scenario">
        You are deploying three underwater listening stations at different locations. Each collects different amounts and kinds of vessel recordings. The radio link is slow and each station runs on a small computer. Design a federated learning strategy that balances detection performance, data availability, communication and compute.
      </Callout>
      <div className="form" style={{ maxWidth: '46rem' }}>
        <div className="field">
          <label className="field-label" htmlFor="ac-d-strategy">
            Training strategy
          </label>
          <select id="ac-d-strategy" className="select" value={d.strategy} onChange={(e) => set({ strategy: e.target.value })}>
            <option value="">Choose…</option>
            <option value="fedavg-frequent">FedAvg, 1 local epoch per round (more rounds)</option>
            <option value="fedavg-local">FedAvg, several local epochs per round (fewer rounds)</option>
            <option value="centralized">Centralized: send all audio to one server</option>
            <option value="local-only">Each station trains alone (no sharing)</option>
            <option value="other">Something else (explain below)</option>
          </select>
        </div>
        {text('data', 'Data collection strategy', 'What will each station record and how will it get labels?')}
        <div className="field">
          <label className="field-label" htmlFor="ac-d-part">
            Station participation
          </label>
          <select id="ac-d-part" className="select" value={d.participation} onChange={(e) => set({ participation: e.target.value })}>
            <option value="">Choose…</option>
            <option value="all">All stations every round</option>
            <option value="available">Whichever stations are online and charged</option>
            <option value="rotate">A rotating subset each round</option>
          </select>
        </div>
        <div className="field">
          <label className="field-label" htmlFor="ac-d-agg">
            Aggregation
          </label>
          <select id="ac-d-agg" className="select" value={d.aggregation} onChange={(e) => set({ aggregation: e.target.value })}>
            <option value="">Choose…</option>
            <option value="fedavg">FedAvg: weighted by sample count</option>
            <option value="mean">Plain mean: every station equal</option>
            <option value="other">Other (explain in the justification)</option>
          </select>
        </div>
        {text('schedule', 'Communication schedule', 'How often do stations send updates, and how much data is that?')}
        <fieldset className="field" style={{ border: 0, padding: 0, margin: 0 }}>
          <legend className="field-label">Evaluation metrics</legend>
          <div className="ac-toggle-list">
            {METRIC_OPTIONS.map((m) => (
              <label key={m}>
                <input type="checkbox" checked={d.metrics.includes(m)} onChange={() => set({ metrics: d.metrics.includes(m) ? d.metrics.filter((x) => x !== m) : [...d.metrics, m] })} />
                {m}
              </label>
            ))}
          </div>
        </fieldset>
        {text('justification', 'Justification', 'Why is this the right design? Use evidence from the measured experiments.')}
        {text('limitations', 'Potential limitations and future improvements')}
        <div className="btn-row">
          <button type="button" className="btn btn-primary" disabled={!d.strategy || !d.aggregation} onClick={() => setReviewed(true)}>
            Review my design
          </button>
          <button type="button" className="btn btn-ghost" onClick={() => download('deployment-design.json', JSON.stringify(d, null, 2))}>
            Download (JSON)
          </button>
        </div>
      </div>
      {reviewed && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-2)' }}>
          <h4>Design checklist</h4>
          <p className="small muted">A guide for self-review, not a grade: it looks for whether you addressed each point, not whether your answer is right.</p>
          <ul style={{ listStyle: 'none', padding: 0, margin: 0, display: 'grid', gap: 'var(--space-2)' }}>
            {RUBRIC.map((r) => {
              const ok = r.check(d);
              return (
                <li key={r.id} className="small">
                  <strong>{ok ? '✓ Addressed' : '○ Not yet'}</strong>: {r.label}
                  {!ok && <div className="muted">{r.hint}</div>}
                </li>
              );
            })}
          </ul>
          {d.strategy === 'centralized' && <Callout title="Consider">Centralized training needs every recording sent over the slow link. Compare that with about 18 MB per station per round of model updates.</Callout>}
          {d.aggregation === 'mean' && <Callout title="Consider">A plain mean gives a station with a few minutes of audio the same say as one with hours. When is that what you want?</Callout>}
          {d.participation === 'available' && <Callout title="Consider">Stations that drop out often are under-represented in the global model. None of the measured runs simulated dropouts, so this would be untested.</Callout>}
        </div>
      )}
    </div>
  );
}

export function AdvancedLevel({ setLevel, experiments }: { setLevel: (l: LearningLevel) => void; experiments: ActionState<ExperimentsResponse> & { run?: () => void } }) {
  const [labSettings] = useSpectrogramSettings('ac.spec.labSettings');
  const lab = useSpectrogramResult('ac.spec.lab');
  const data = 'data' in experiments ? experiments.data?.results : undefined;
  return (
    <>
      <LevelIntro
        level="advanced"
        objectives={['Design an audio representation for a specific goal.', 'Form a hypothesis about a federated experiment and test it against measured results.', 'Judge what the evidence does and does not support.', 'Propose and justify a real-world deployment.']}
      >
        <p>Here you make the decisions. Predict first, then look at the evidence, and justify your conclusions. Everything you can select corresponds to a real training run; anything else is clearly a design exercise.</p>
      </LevelIntro>

      <LearningCard id="a1" n="A1" title="Custom spectrogram lab" objective="Design an audio representation for a specific analysis goal." actions={<DevButton content={spectrogramDev('Custom spectrogram lab', labSettings, lab)} />}>
        <SpectrogramLab />
      </LearningCard>

      <LearningCard id="a2" n="A2" title="Experiment Lab (A2–A4): configure, predict, compare, evaluate" objective="Make a hypothesis, then test it against measured training runs." actions={<DevButton content={{ ...experimentsDev(data), title: 'Experiment Lab: configuration to run mapping', data: data?.experiments.map((e) => ({ id: e.id, method: e.method, partition: e.partition, local_epochs: e.local_epochs, run_id: e.run_id, test_roc_auc: e.test?.roc_auc ?? null })) }} />}>
        {data ? (
          <ExperimentLab data={data} />
        ) : experiments.status === 'error' ? (
          <ApiErrorState error={experiments.error} onRetry={experiments.run} />
        ) : (
          <LoadingState label="Loading measured results…" />
        )}
      </LearningCard>

      <LearningCard id="a5" n="A5" title="Design a real-world deployment" objective="Create and justify your own federated learning strategy." actions={<DevButton content={conceptDev('Deployment challenge', ['Your answers stay in this browser tab; nothing is sent to the server', 'The checklist looks for whether each rubric point is addressed (keyword cues), not whether it is correct', 'Measured facts you can cite: model size, bytes per round, test ROC-AUC per configuration'], { data: data ? { model_state_bytes: data.model.state_dict_bytes, experiments: data.experiments.map((e) => ({ id: e.id, test_roc_auc: e.test?.roc_auc ?? null, bytes_total: e.federated?.bytes_total ?? null, rounds: e.federated?.total_rounds ?? null })) } : undefined })} />}>
        <DeploymentChallenge />
        <Takeaway>There is no single right design. A good one fits the constraints, is honest about what was and wasn't tested, and says how it would be checked.</Takeaway>
      </LearningCard>

      <LevelFooter
        level="advanced"
        setLevel={setLevel}
        message={
          <>
            <strong>You’ve gone from learner to experimenter to designer.</strong>
            <p className="small">Revisit any level at any time; your settings, predictions and designs stay until you refresh the page.</p>
          </>
        }
      />
    </>
  );
}
