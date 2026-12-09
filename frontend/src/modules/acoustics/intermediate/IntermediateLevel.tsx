import { useModuleState } from '../../../app/AppStateContext';
import { formatInt } from '../../../components/format';
import { Quiz } from '../../../components/Quiz';
import { ApiErrorState, LoadingState } from '../../../components/StatusMessage';
import type { ActionState } from '../../../hooks/useApiAction';
import { LevelFooter, LevelIntro } from '../levels';
import { SpectrogramPanel, useSpectrogramResult, useSpectrogramSettings } from '../SpectrogramExplorer';
import { ExperimentComparison } from '../shared/ExperimentComparison';
import { CALC_KEY, FedAvgCalculator } from '../shared/FedAvgCalculator';
import { DevButton } from '../shared/DeveloperView';
import { experimentsDev, fedavgDev, partitionDev, spectrogramDev } from '../shared/devContent';
import { PARTITION_LABEL, STATION_COLOR, pct } from '../shared/experiments';
import { Callout, LearningCard, Notice, Provenance, Takeaway, Term, TryThis } from '../shared/Learning';
import type { ExperimentsResponse, ExperimentsResult, FedAvgResponse, LearningLevel, PartitionClient } from '../types';

/* ---------- I2: Who has which data? (real partitions) ---------- */

const DAY_NAMES: Record<string, string> = { '20220624': '24 Jun', '20220625': '25 Jun', '20220626': '26 Jun', '20220628': '28 Jun' };

function StationBars({ clients }: { clients: PartitionClient[] }) {
  const max = Math.max(...clients.map((c) => c.windows));
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-3)' }}>
      <ul className="ac-legend" aria-label="Classes">
        <li>
          <span className="swatch" style={{ display: 'inline-block', width: 14, height: 14, background: 'var(--color-ink)', borderRadius: 3, marginRight: 6 }} aria-hidden />
          Vessel windows
        </li>
        <li>
          <span className="swatch" style={{ display: 'inline-block', width: 14, height: 14, background: 'var(--color-chart-light)', borderRadius: 3, marginRight: 6 }} aria-hidden />
          Background (no vessel)
        </li>
      </ul>
      {clients.map((c, i) => (
        <div key={c.client} className="meter">
          <div className="meter-head">
            <strong>
              <span style={{ display: 'inline-block', width: 10, height: 10, borderRadius: 999, background: STATION_COLOR[i], marginRight: 6 }} aria-hidden />
              {c.client}
            </strong>
            <span>
              {formatInt(c.windows)} windows · {pct(c.vessel_share)} vessel
            </span>
          </div>
          <div style={{ display: 'flex', gap: 2, width: `${(c.windows / max) * 100}%` }} role="img" aria-label={`${c.client}: ${c.vessel} vessel windows and ${c.no_vessel} background windows`}>
            <span style={{ flex: c.vessel, height: '1.5rem', background: 'var(--color-ink)', borderRadius: '4px 0 0 4px', color: 'var(--color-surface)', fontSize: '0.85rem', paddingLeft: 6, lineHeight: '1.5rem' }}>
              {formatInt(c.vessel)}
            </span>
            <span style={{ flex: c.no_vessel, height: '1.5rem', background: 'var(--color-chart-light)', borderRadius: '0 4px 4px 0', fontSize: '0.85rem', paddingLeft: 6, lineHeight: '1.5rem' }}>
              {formatInt(c.no_vessel)}
            </span>
          </div>
        </div>
      ))}
    </div>
  );
}

const srcOf = (c: PartitionClient) => c.sources_all ?? c.sources_top;

function SourceTable({ clients }: { clients: PartitionClient[] }) {
  const total = (s: string) => clients.reduce((a, c) => a + (srcOf(c)[s] ?? 0), 0);
  const sources = [...new Set(clients.flatMap((c) => Object.keys(srcOf(c))))].filter((s) => total(s) >= 50).sort((a, b) => total(b) - total(a));
  const days = [...new Set(clients.flatMap((c) => Object.keys(c.recording_days)))].sort();
  return (
    <div className="table-scroll">
      <table className="result-table">
        <caption className="small" style={{ textAlign: 'left', fontWeight: 600 }}>
          Vessel windows per station: by sound source heard (sources with at least 50 windows; a window can contain several) and by recording day
        </caption>
        <thead>
          <tr>
            <th scope="col">Sound source / day</th>
            {clients.map((c) => (
              <th key={c.client} scope="col" className="num">
                {c.client}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {sources.map((s) => (
            <tr key={s}>
              <th scope="row">{s}</th>
              {clients.map((c) => (
                <td key={c.client} className="num">
                  {srcOf(c)[s] ? formatInt(srcOf(c)[s]) : <span className="muted">0</span>}
                </td>
              ))}
            </tr>
          ))}
          {days.map((d) => (
            <tr key={d}>
              <th scope="row">Recorded {DAY_NAMES[d] ?? d}</th>
              {clients.map((c) => (
                <td key={c.client} className="num">
                  {c.recording_days[d] ? formatInt(c.recording_days[d]) : <span className="muted">0</span>}
                </td>
              ))}
            </tr>
          ))}
          <tr>
            <th scope="row">Background files (5 min each)</th>
            {clients.map((c) => (
              <td key={c.client} className="num">
                {c.background_files}
              </td>
            ))}
          </tr>
        </tbody>
      </table>
    </div>
  );
}

function ClientDistribution({ data }: { data: ExperimentsResult }) {
  const [scheme, setScheme] = useModuleState<'iid' | 'day'>('ac.i2.scheme', 'iid');
  const clients = data.partitions[scheme];
  const total = clients.reduce((a, c) => a + c.windows, 0);
  const big = [...new Set(clients.flatMap((c) => Object.keys(srcOf(c))))].filter((s) => clients.reduce((a, c) => a + (srcOf(c)[s] ?? 0), 0) >= 50);
  const sourcesPer = clients.map((c) => big.filter((s) => srcOf(c)[s]).length);
  const missing = scheme === 'day' ? big.filter((s) => clients.some((c) => !srcOf(c)[s])) : [];
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-4)' }}>
      <div className="segmented" role="group" aria-label="Partition">
        {(['iid', 'day'] as const).map((s) => (
          <button key={s} type="button" aria-pressed={scheme === s} onClick={() => setScheme(s)}>
            {PARTITION_LABEL[s]}
          </button>
        ))}
      </div>
      <p className="small">
        {scheme === 'iid'
          ? 'IID: every training window was dealt to a random station (keeping the vessel share equal). Each station sees a small copy of the whole dataset.'
          : 'By day: each station only has recordings from its own days, as if each listened at a different time. Each also got its own stretch of background noise, sized so the vessel share stays about the same. What differs is what they heard, not how many labels of each kind they hold.'}
      </p>
      <StationBars clients={clients} />
      <SourceTable clients={clients} />
      <p className="small">
        Total: <strong>{formatInt(total)}</strong> training windows (3 s each). Validation ({formatInt(data.dataset.split_counts.val.windows)}) and test (
        {formatInt(data.dataset.split_counts.test.windows)}) stay with the server and are never split.
      </p>
      <Provenance source="Measured training run" computation="Precomputed" note="the exact partitions used for training" />
      <Notice>
        {scheme === 'iid' ? (
          <>The three stations look almost identical: same vessel share, the same sound sources in similar amounts, recordings from every day.</>
        ) : (
          <>
            The stations now differ in size ({clients.map((c) => formatInt(c.windows)).join(' / ')} windows) and in what they heard: they hear {sourcesPer.join(', ')} of the {big.length} common sources, and{' '}
            {missing.length > 0 ? (
              <>
                {missing.slice(0, 4).join(', ')}
                {missing.length > 4 ? ' and others' : ''} are never heard at one or more stations.
              </>
            ) : (
              'some sources appear at only one station.'
            )}{' '}
            The vessel share is still similar, so this is a skew in <em>conditions and vessel types</em>, not in labels.
          </>
        )}
      </Notice>
      <Callout title="Guided question">Why might stations trained on different data end up with different model parameters? Write down your answer, then check it against the per-station curves in card I4.</Callout>
    </div>
  );
}

/* ---------- I5: analysis ---------- */

function OpenQuestion({ q, hint, answer }: { q: string; hint: string; answer: string }) {
  const [text, setText] = useModuleState<string>(`ac.i5.${q}`, '');
  const [show, setShow] = useModuleState<'none' | 'hint' | 'answer'>(`ac.i5.show.${q}`, 'none');
  return (
    <div className="card inset" style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-2)' }}>
      <label htmlFor={`q-${q}`} style={{ fontWeight: 600 }}>
        {q}
      </label>
      <textarea id={`q-${q}`} className="ac-textarea" value={text} onChange={(e) => setText(e.target.value)} placeholder="Your answer…" />
      <div className="btn-row">
        <button type="button" className="btn btn-ghost" onClick={() => setShow('hint')}>
          Hint
        </button>
        <button type="button" className="btn btn-secondary" disabled={text.trim().length < 10} onClick={() => setShow('answer')} title={text.trim().length < 10 ? 'Write your answer first' : undefined}>
          Compare with an explanation
        </button>
      </div>
      {show !== 'none' && (
        <Callout title={show === 'hint' ? 'Hint' : 'One good explanation'}>
          <p>{show === 'hint' ? hint : answer}</p>
        </Callout>
      )}
    </div>
  );
}

export function IntermediateLevel({ setLevel, experiments }: { setLevel: (l: LearningLevel) => void; experiments: ActionState<ExperimentsResponse> & { run?: () => void } }) {
  const [settings] = useSpectrogramSettings('ac.spec.settings');
  const spec = useSpectrogramResult('ac.spec.result');
  const [calcState] = useModuleState<ActionState<FedAvgResponse>>(CALC_KEY, { status: 'idle' });
  const calc = 'data' in calcState ? calcState.data : undefined;
  const data = 'data' in experiments ? experiments.data?.results : undefined;

  const loading = experiments.status === 'loading' || experiments.status === 'idle';
  const needsData = (body: (d: ExperimentsResult) => JSX.Element) =>
    data ? body(data) : experiments.status === 'error' ? <ApiErrorState error={experiments.error} onRetry={experiments.run} /> : loading ? <LoadingState label="Loading measured results…" /> : null;

  return (
    <>
      <LevelIntro
        level="intermediate"
        objectives={[
          'Analyze how audio preprocessing changes what the CNN receives.',
          'Compare IID and non-IID station data using the real partitions.',
          'Calculate FedAvg aggregation weights.',
          'Compare centralized and federated training using measured results.',
        ]}
      >
        <p>Now you use the tools. Every chart here is either computed live from your settings or loaded from real training runs, and each one says which.</p>
      </LevelIntro>

      <LearningCard id="i1" n="I1" title="Spectrogram explorer" objective="Analyze how audio settings change the picture the CNN receives." actions={<DevButton content={spectrogramDev('Spectrogram explorer', settings, spec)} />}>
        <p className="small">
          Each preset trades one kind of detail for another. A longer <Term def="The number of samples in each Fourier transform window.">FFT window</Term> separates
          close tones but blurs quick events; fewer <Term def="Frequency bands spaced like human hearing: narrow at low frequencies, wide at high ones.">Mel bands</Term>{' '}
          make a smaller image with less frequency detail.
        </p>
        <SpectrogramPanel variant="presets" settingsKey="ac.spec.settings" resultKey="ac.spec.result" />
        <TryThis>
          <ul style={{ margin: 0, paddingLeft: '1.2rem' }}>
            <li>Compare <strong>PANN default</strong> with <strong>Engine tones</strong>. Which low-frequency lines become easier to see?</li>
            <li>Switch between <strong>Sharper in time</strong> and <strong>Sharper in frequency</strong>. What do you gain and lose in each?</li>
            <li>Compare <strong>64</strong> and <strong>32</strong> Mel bands (Fewer Mel bands), then a vessel recording and a background recording.</li>
          </ul>
        </TryThis>
        <Callout title="Keep in mind">
          Changing the picture here does not retrain the CNN. All measured models used the PANN default (64 × 301), so we can't say from this page whether another setting would detect vessels better.
        </Callout>
      </LearningCard>

      <LearningCard id="i2" n="I2" title="Who has which data?" objective="Understand how the station partitions differ, and why non-IID data matters." actions={<DevButton content={partitionDev(data)} />}>
        <p className="small">
          In centralized learning all training data sits in one place. In federated learning each station keeps its own. With <Term def="Independent and identically distributed: every station's data looks like a random sample of the same whole.">IID</Term> data every station looks like the whole; with <Term def="Stations' data differ in a meaningful way, for example different vessel types, times or conditions.">non-IID</Term> data they differ.
        </p>
        {needsData((d) => (
          <ClientDistribution data={d} />
        ))}
        <Takeaway>Stations may learn different patterns because they hear different things. That can change how well the averaged global model works.</Takeaway>
      </LearningCard>

      <LearningCard id="i3" n="I3" title="How much does each station contribute?" objective="Apply weighted averaging and see how sample counts set each station's influence." actions={<DevButton content={fedavgDev(calc)} />}>
        <p className="small">
          Federated Averaging (FedAvg) weights each station by its share of the data: <strong>w<sub>k</sub> = n<sub>k</sub> / N</strong>, and the global model is{' '}
          <strong>θ = Σ w<sub>k</sub> θ<sub>k</sub></strong>. Here each station's model is a toy vector of three numbers so you can see the arithmetic.
        </p>
        <FedAvgCalculator experiments={data} />
        <TryThis>
          <ol style={{ margin: 0, paddingLeft: '1.2rem' }}>
            <li>Raise Station 1's samples and aggregate again. How do all three weights change?</li>
            <li>Switch between balanced and skewed labels without changing the counts. Do the weights change?</li>
            <li>Give all stations the same count. How does the FedAvg vector compare with the plain mean?</li>
            <li>Load the real by-day station sizes. Which station dominates, and why?</li>
          </ol>
        </TryThis>
        <Takeaway>FedAvg counts how much data a station has, not what kind. Equal weights don't guarantee equal quality: what each station heard still shapes the global model.</Takeaway>
      </LearningCard>

      <LearningCard id="i4" n="I4" title="Compare training experiments" objective="Analyze measured differences between centralized and federated training." actions={<DevButton content={experimentsDev(data)} />}>
        {needsData((d) => (
          <ExperimentComparison data={d} />
        ))}
      </LearningCard>

      <LearningCard id="i5" n="I5" title="Analyze your observations" objective="Connect what you saw to federated learning concepts.">
        <Quiz
          question="In the calculator, why do the weights stay the same when you switch from balanced to skewed labels?"
          options={[
            { id: 'b', label: 'The server re-balances the classes before averaging', feedback: 'Plain FedAvg never looks at the labels.' },
            { id: 'c', label: 'Skewed labels always give equal weights', feedback: 'The weights only looked unchanged because the counts were the same; change a count and they move.' },
            { id: 'a', label: 'FedAvg weights use only the number of samples, not which classes they contain', correct: true, feedback: 'Right. Weights depend on n_k alone.' },
          ]}
          explanation="This is why non-IID data is a problem FedAvg alone doesn't solve: it can't see what each station's data contains."
        />
        <Quiz
          question="A station's sample count doubles while the others stay the same. What happens to the global model?"
          options={[
            { id: 'b', label: 'Nothing; every station always counts equally', feedback: 'That is the plain mean. FedAvg weights by sample count.' },
            { id: 'a', label: 'It moves toward that station’s parameters', correct: true, feedback: 'Right: that station’s weight n_k/N grows and the others shrink.' },
            { id: 'c', label: 'Only that station’s model is used', feedback: 'It gets more weight, but the others still count.' },
          ]}
        />
        <Quiz
          question="Why might accuracy alone be a poor way to judge this vessel detector?"
          options={[
            { id: 'a', label: 'About two thirds of the windows contain vessels, so a model that always says “vessel” already gets about 67% accuracy', correct: true, feedback: 'Right. Balanced accuracy, recall per class and ROC-AUC show what accuracy hides.' },
            { id: 'b', label: 'Accuracy is always misleading', feedback: 'It is fine when classes are balanced and errors cost the same; here neither is quite true.' },
            { id: 'c', label: 'Accuracy cannot be measured for audio', feedback: 'It can; it just hides which class the errors are in.' },
          ]}
        />
        <OpenQuestion
          q="What differences did you see between IID and by-day training?"
          hint="Look at the validation ROC-AUC curves, the per-station curves before averaging, and the test results by distance."
          answer="Compare where each curve ends and how much it moves between rounds. With by-day data each station only heard some vessels, so the local models can disagree more before averaging. Whether that lowers the final score is an empirical question; check the measured table, and remember that each configuration ran once, so small gaps may be noise."
        />
        <OpenQuestion
          q="What trade-offs exist between centralized and federated learning?"
          hint="Think about where the data lives, what travels over the network, how many rounds training takes, and what the server can and can't check."
          answer="Centralized training sees all data at once and needs no rounds of communication, but it requires moving every recording to one place. Federated training keeps recordings local and sends only parameters (here about 18 MB per station per round), but it needs many rounds, can suffer when stations' data differ, and the server can't inspect the data to find problems."
        />
      </LearningCard>

      <LevelFooter
        level="intermediate"
        setLevel={setLevel}
        message={
          <>
            <strong>You’ve explored how federated learning behaves under different conditions.</strong>
            <p className="small">Now apply what you know: design an experiment, predict the result, and judge it against the measured evidence.</p>
          </>
        }
      />
    </>
  );
}
