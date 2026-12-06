import { useEffect, useMemo, useState } from 'react';
import { useModuleState } from '../../../app/AppStateContext';
import { formatInt } from '../../../components/format';
import { Quiz } from '../../../components/Quiz';
import { LevelFooter, LevelIntro } from '../levels';
import { PANN_DEFAULT } from '../presets';
import { SpectrogramPanel, useSpectrogramResult } from '../SpectrogramExplorer';
import { DevButton } from '../shared/DeveloperView';
import { cnnDev, conceptDev, spectrogramDev } from '../shared/devContent';
import { STATION_COLOR } from '../shared/experiments';
import { LearningCard, Notice, Provenance, Takeaway, Term } from '../shared/Learning';
import type { ExperimentsResult, LearningLevel } from '../types';

/* ---------- B1: Why listen underwater? ---------- */

const SCENE: Record<string, { title: string; text: string }> = {
  vessel: { title: 'Vessel', text: 'Engines and propellers make steady tones and broadband noise that travel far underwater, much farther than light.' },
  waves: { title: 'Sound waves', text: 'Sound travels about 1,500 m/s in water, more than four times faster than in air. Waves, rain, animals and other boats add noise.' },
  stations: {
    title: 'Listening stations',
    text: 'Each station has a hydrophone (an underwater microphone) and a small computer. Stations sit in different places, so each hears different vessels, depths and noise.',
  },
  server: {
    title: 'Aggregation server',
    text: 'A server combines what the stations learned into one shared model. It never needs their raw audio: hours of 32 kHz recordings are costly to send over a weak link.',
  },
};

function DomainScene() {
  const [sel, setSel] = useModuleState<string>('ac.b1.sel', 'stations');
  const hit = (id: string) => ({
    className: `hit ${sel === id ? 'active' : ''}`,
    role: 'button',
    tabIndex: 0,
    'aria-pressed': sel === id,
    'aria-label': SCENE[id].title,
    onClick: () => setSel(id),
    onKeyDown: (e: React.KeyboardEvent) => (e.key === 'Enter' || e.key === ' ') && (e.preventDefault(), setSel(id)),
  });
  const stations = [
    { x: 120, y: 250 },
    { x: 330, y: 280 },
    { x: 540, y: 245 },
  ];
  return (
    <div className="grid-2" style={{ alignItems: 'start' }}>
      <svg className="ac-scene" viewBox="0 0 660 330" aria-label="An underwater scene: a vessel, sound waves, three listening stations on the seabed and a server on shore. Select a part to learn about it.">
        <rect x={0} y={0} width={660} height={70} fill="var(--color-surface)" />
        <line x1={0} y1={70} x2={660} y2={70} stroke="#257de0" strokeWidth={2} />
        <rect x={0} y={300} width={660} height={30} fill="var(--color-chart-light)" />
        <g {...hit('server')}>
          <rect className="ring" x={560} y={14} width={80} height={44} rx={6} fill="var(--color-ink)" stroke="transparent" strokeWidth={0} />
          <text x={600} y={41} textAnchor="middle" fontSize={13} fill="var(--color-surface)">
            Server
          </text>
        </g>
        <g {...hit('vessel')}>
          <path className="ring" d="M220,58 L330,58 L315,78 L235,78 Z" fill="var(--color-ink-soft)" stroke="transparent" />
          <rect x={258} y={40} width={36} height={18} fill="var(--color-ink-soft)" />
          <text x={275} y={30} textAnchor="middle" fontSize={13} fill="var(--color-ink)">
            Vessel
          </text>
        </g>
        <g {...hit('waves')}>
          {[0, 0.8, 1.6].map((d) => (
            <circle key={d} className="ac-wave ring" cx={275} cy={88} r={60} fill="none" stroke="#257de0" strokeWidth={2} style={{ animationDelay: `${d}s` }} />
          ))}
          <rect x={150} y={90} width={250} height={90} fill="transparent" />
          <text x={275} y={190} textAnchor="middle" fontSize={13} fill="var(--color-muted)">
            sound waves
          </text>
        </g>
        <g {...hit('stations')}>
          {stations.map((s, i) => (
            <g key={i}>
              <line x1={s.x} y1={s.y} x2={s.x} y2={300} stroke="var(--color-ink)" strokeWidth={2} />
              <circle className="ring" cx={s.x} cy={s.y} r={13} fill={STATION_COLOR[i]} stroke="var(--color-surface)" strokeWidth={2} />
              <text x={s.x} y={s.y - 20} textAnchor="middle" fontSize={13} fill="var(--color-ink)">
                Station {'ABC'[i]}
              </text>
            </g>
          ))}
        </g>
        {stations.map((s, i) => (
          <line key={i} x1={s.x} y1={s.y - 14} x2={600} y2={58} stroke="var(--color-chart-gray)" strokeDasharray="4 5" />
        ))}
      </svg>
      <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-3)' }}>
        <div className="segmented" role="group" aria-label="Scene parts" style={{ flexWrap: 'wrap' }}>
          {Object.entries(SCENE).map(([id, s]) => (
            <button key={id} type="button" aria-pressed={sel === id} onClick={() => setSel(id)}>
              {s.title}
            </button>
          ))}
        </div>
        <div className="ac-callout" aria-live="polite">
          <span className="ac-callout-title">{SCENE[sel].title}</span>
          <p className="small">{SCENE[sel].text}</p>
        </div>
        <p className="small">
          Uses: maritime monitoring, vessel detection near ports and protected areas, environmental monitoring and distributed sensor networks running on small edge
          computers.
        </p>
      </div>
    </div>
  );
}

/* ---------- B2: pipeline ---------- */

const PIPELINE = [
  { title: 'Hydrophone', what: 'Records underwater sound as a waveform.', why: 'Sound is how we detect vessels underwater.', input: 'Pressure waves in the water', output: '3 s of audio (32,000 numbers per second)' },
  { title: 'Spectrogram', what: 'Turns the audio into an image of frequency over time.', why: 'Engine tones become visible patterns a CNN can learn.', input: '3 s of audio', output: 'A 64 × 301 image (frequency bands × time steps)' },
  { title: 'Local CNN', what: 'Each station trains its own copy of the model on its own recordings.', why: 'Raw audio never leaves the station.', input: 'Spectrograms with labels (vessel / no vessel)', output: 'Updated model parameters (millions of numbers)' },
  { title: 'FedAvg', what: 'The server averages the stations’ parameters, weighted by how much data each has.', why: 'Combines what every station learned into one model.', input: 'Parameters from every station', output: 'One global model' },
  { title: 'Global model', what: 'The combined model is sent back to every station for the next round.', why: 'Each station benefits from vessels it never heard itself.', input: 'Global parameters', output: 'Better detection at every station' },
];

function Pipeline({ params }: { params?: number }) {
  const [sel, setSel] = useModuleState<number>('ac.b2.sel', 0);
  const [playing, setPlaying] = useState(false);
  useEffect(() => {
    if (!playing) return;
    const t = window.setInterval(() => setSel((s) => (s + 1) % PIPELINE.length), 2200);
    return () => window.clearInterval(t);
  }, [playing, setSel]);
  const p = PIPELINE[sel];
  const output = sel === 2 && params ? `Updated model parameters (${formatInt(params)} numbers)` : p.output;
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-4)' }}>
      <ol className="ac-steps" aria-label="Pipeline steps">
        {PIPELINE.map((s, i) => (
          <li key={s.title}>
            <button type="button" className="ac-step" aria-current={sel === i ? 'step' : undefined} onClick={() => (setPlaying(false), setSel(i))}>
              <span className="ac-step-label">Step {i + 1}</span>
              <strong>{s.title}</strong>
            </button>
          </li>
        ))}
      </ol>
      <div className="ac-detail-grid" aria-live="polite">
        <div>
          <span className="ac-step-label">What happens</span>
          <span className="small">{p.what}</span>
        </div>
        <div>
          <span className="ac-step-label">Why it's needed</span>
          <span className="small">{p.why}</span>
        </div>
        <div>
          <span className="ac-step-label">Goes in</span>
          <span className="small">{p.input}</span>
        </div>
        <div>
          <span className="ac-step-label">Comes out</span>
          <span className="small">{output}</span>
        </div>
      </div>
      <div className="btn-row">
        <button type="button" className="btn btn-secondary" onClick={() => setPlaying((v) => !v)}>
          {playing ? 'Pause' : 'Play the pipeline'}
        </button>
      </div>
    </div>
  );
}

/* ---------- B4: How does a CNN learn? ---------- */

const CNN_STAGES = [
  { id: 'input', title: 'Input', text: 'The log-Mel spectrogram: 64 frequency bands × 301 time steps for 3 s of audio. To the CNN it is just a grid of numbers, one per cell; the colors on this page are only there for your eyes.' },
  { id: 'filters', title: 'Filters', text: 'Small grids of learned weights (for example 3 × 3) slide across the image. Each filter responds strongly to one local pattern, such as a horizontal line (a steady tone).' },
  { id: 'maps', title: 'Feature maps', text: 'The output of one filter at every position. Bright where the pattern is present. MobileNetV2 computes hundreds of these at each layer.' },
  { id: 'activation', title: 'Activation', text: 'A simple function (ReLU6 in MobileNetV2: negative values become 0, values are capped at 6) lets the network combine patterns non-linearly.' },
  { id: 'pooling', title: 'Pooling', text: 'Shrinks the maps by keeping the strongest or average responses, so later layers see larger regions and small shifts in time don’t matter.' },
  { id: 'output', title: 'Classification', text: 'Deep layers combine simple patterns into complex ones (harmonic stacks, propeller rhythm). A final layer turns them into one score: how likely a vessel is present.' },
];

/** A tiny illustrative spectrogram with a steady tone and a click, and two 3x3 filters. */
const DEMO_IMG = (() => {
  const H = 9;
  const W = 14;
  const img = Array.from({ length: H }, () => Array(W).fill(0.1));
  for (let x = 0; x < W; x++) img[3][x] = 1; // steady engine tone
  for (let y = 0; y < H; y++) img[y][9] = Math.max(img[y][9], 0.8); // short broadband click
  return img;
})();
const FILTERS: Record<string, { label: string; k: number[][] }> = {
  horizontal: { label: 'Horizontal-line filter', k: [[-1, -1, -1], [2, 2, 2], [-1, -1, -1]] },
  vertical: { label: 'Vertical-line filter', k: [[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]] },
};

function conv(img: number[][], k: number[][]) {
  const out: number[][] = [];
  for (let y = 0; y < img.length - 2; y++) {
    out.push([]);
    for (let x = 0; x < img[0].length - 2; x++) {
      let s = 0;
      for (let u = 0; u < 3; u++) for (let v = 0; v < 3; v++) s += k[u][v] * img[y + u][x + v];
      out[y].push(Math.max(0, s)); // ReLU
    }
  }
  return out;
}

function Grid({ data, label, max }: { data: number[][]; label: string; max: number }) {
  const c = 16;
  return (
    <figure style={{ margin: 0 }}>
      <svg viewBox={`0 0 ${data[0].length * c} ${data.length * c}`} style={{ width: data[0].length * c * 1.4, maxWidth: '100%', height: 'auto' }} role="img" aria-label={label}>
        {data.map((row, y) =>
          row.map((v, x) => <rect key={`${x}-${y}`} x={x * c} y={y * c} width={c - 1} height={c - 1} fill={`color-mix(in srgb, #257de0 ${Math.round((Math.min(v, max) / max) * 100)}%, var(--color-surface))`} stroke="var(--color-border-strong)" strokeWidth={0.5} />),
        )}
      </svg>
      <figcaption className="small muted">{label}</figcaption>
    </figure>
  );
}

function CnnStages({ model }: { model?: ExperimentsResult['model'] }) {
  const [stage, setStage] = useModuleState<string>('ac.b4.stage', 'input');
  const [filter, setFilter] = useModuleState<string>('ac.b4.filter', 'horizontal');
  const map = useMemo(() => conv(DEMO_IMG, FILTERS[filter].k), [filter]);
  const s = CNN_STAGES.find((x) => x.id === stage)!;
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-4)' }}>
      <ol className="ac-steps" aria-label="CNN stages">
        {CNN_STAGES.map((x, i) => (
          <li key={x.id}>
            <button type="button" className="ac-step" aria-current={stage === x.id ? 'step' : undefined} onClick={() => setStage(x.id)}>
              <span className="ac-step-label">{i + 1}</span>
              <strong>{x.title}</strong>
            </button>
          </li>
        ))}
      </ol>
      <p aria-live="polite">{s.text}</p>
      <div className="card inset" style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-3)' }}>
        <strong>Try a filter</strong>
        <div className="segmented" role="group" aria-label="Filter">
          {Object.entries(FILTERS).map(([id, f]) => (
            <button key={id} type="button" aria-pressed={filter === id} onClick={() => setFilter(id)}>
              {f.label}
            </button>
          ))}
        </div>
        <div className="grid-2" style={{ alignItems: 'end' }}>
          <Grid data={DEMO_IMG} label="Input: a steady tone (row) and a short click (column)" max={1} />
          <Grid data={map} label={`Feature map after ${FILTERS[filter].label.toLowerCase()} and ReLU`} max={4} />
        </div>
        <p className="small">
          {filter === 'horizontal'
            ? 'The horizontal filter lights up along the steady tone: the kind of pattern an engine makes.'
            : 'The vertical filter lights up at the click: short, broadband events.'}{' '}
          A real CNN <em>learns</em> its filter values from labeled examples instead of us choosing them.
        </p>
        <Provenance source="Illustrative example" computation="Live" note="a toy 9 × 14 image and hand-made filters, computed in your browser" />
      </div>
      {model && (
        <p className="small">
          The model used in every experiment here is <strong>PANN MobileNetV2</strong>, pretrained on AudioSet (millions of everyday sounds) and fine-tuned to answer
          one question: is a vessel present? It has <strong>{formatInt(model.total_parameters)}</strong> parameters in total, ending in a new one-output head.
        </p>
      )}
    </div>
  );
}

/* ---------- B5: How do stations collaborate? ---------- */

const ROUND_STEPS = [
  { title: 'Send the global model', text: 'The server sends the current global model to every station.' },
  { title: 'Train locally', text: 'Each station trains its copy on its own recordings for a short while. The audio stays at the station.' },
  { title: 'Upload updates', text: 'Each station sends back its updated model parameters (not audio).' },
  { title: 'Aggregate', text: 'The server averages the parameters. Stations with more data count for more.' },
  { title: 'New global model', text: 'The averaged model becomes the new global model, and the next round starts.' },
];

function RoundAnimation() {
  const [step, setStep] = useModuleState<number>('ac.b5.step', 0);
  const [playing, setPlaying] = useState(false);
  const [round, setRound] = useModuleState<number>('ac.b5.round', 1);
  useEffect(() => {
    if (!playing) return;
    const t = window.setInterval(() => {
      setStep((s) => {
        if (s === ROUND_STEPS.length - 1) {
          setRound((r) => r + 1);
          return 0;
        }
        return s + 1;
      });
    }, 1800);
    return () => window.clearInterval(t);
  }, [playing, setStep, setRound]);
  const st = [
    { x: 110, y: 230 },
    { x: 330, y: 230 },
    { x: 550, y: 230 },
  ];
  const server = { x: 330, y: 50 };
  const down = step === 0 || step === 4;
  const up = step === 2;
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-3)' }}>
      <svg className="ac-scene" viewBox="0 0 660 300" role="img" aria-label={`Round ${round}, step ${step + 1}: ${ROUND_STEPS[step].title}. ${ROUND_STEPS[step].text}`}>
        <rect x={server.x - 70} y={server.y - 28} width={140} height={56} rx={8} fill={step === 3 ? 'var(--color-orange)' : 'var(--color-ink)'} />
        <text x={server.x} y={server.y - 4} textAnchor="middle" fontSize={14} fill="var(--color-surface)" fontWeight={600}>
          Server
        </text>
        <text x={server.x} y={server.y + 15} textAnchor="middle" fontSize={12} fill="var(--color-surface)">
          {step === 3 ? 'FedAvg' : step === 4 ? 'global model ✓' : 'global model'}
        </text>
        {st.map((s, i) => (
          <g key={i}>
            <line x1={s.x} y1={s.y - 30} x2={server.x} y2={server.y + 28} stroke={down || up ? 'var(--color-ink)' : 'var(--color-border-strong)'} strokeWidth={down || up ? 2.5 : 1.5} strokeDasharray={down || up ? undefined : '4 5'} />
            {(down || up) && (
              <circle r={7} fill={down ? 'var(--color-ink)' : STATION_COLOR[i]} stroke="var(--color-surface)" strokeWidth={2} cx={down ? (s.x * 2 + server.x) / 3 : (s.x + server.x * 2) / 3} cy={down ? ((s.y - 30) * 2 + server.y + 28) / 3 : (s.y - 30 + (server.y + 28) * 2) / 3} />
            )}
            <rect x={s.x - 75} y={s.y - 30} width={150} height={62} rx={8} fill="var(--color-surface)" stroke={STATION_COLOR[i]} strokeWidth={step === 1 ? 4 : 2} />
            <text x={s.x} y={s.y - 8} textAnchor="middle" fontSize={13} fontWeight={600} fill="var(--color-ink)">
              Station {'ABC'[i]}
            </text>
            <text x={s.x} y={s.y + 12} textAnchor="middle" fontSize={12} fill="var(--color-muted)">
              {step === 1 ? 'training on local audio…' : 'local audio stays here'}
            </text>
          </g>
        ))}
        <text x={20} y={290} fontSize={12} fill="var(--color-muted)">
          Round {round} · step {step + 1} of 5
        </text>
      </svg>
      <ol className="ac-steps" aria-label="Steps of one round">
        {ROUND_STEPS.map((s, i) => (
          <li key={s.title}>
            <button type="button" className="ac-step" aria-current={step === i ? 'step' : undefined} onClick={() => (setPlaying(false), setStep(i))}>
              <span className="ac-step-label">Step {i + 1}</span>
              <strong>{s.title}</strong>
            </button>
          </li>
        ))}
      </ol>
      <p aria-live="polite">{ROUND_STEPS[step].text}</p>
      <div className="btn-row">
        <button type="button" className="btn btn-primary" onClick={() => setPlaying((p) => !p)}>
          {playing ? 'Pause' : 'Play'}
        </button>
        <button type="button" className="btn btn-secondary" onClick={() => (setPlaying(false), setStep((s) => (s + 1) % 5))}>
          Next step
        </button>
        <button type="button" className="btn btn-ghost" onClick={() => (setPlaying(false), setStep(0), setRound(1))}>
          Reset
        </button>
      </div>
      <Provenance source="Illustrative example" computation="Static" note="a diagram of one round; the measured runs used 6 to 17 rounds" />
    </div>
  );
}

/* ---------- B6: quiz ---------- */

const QUIZ = [
  {
    q: 'What does a hydrophone record?',
    options: [
      { id: 'a', label: 'Sound (pressure waves) under water', correct: true, feedback: 'Right: a hydrophone is an underwater microphone.' },
      { id: 'b', label: 'Pictures of passing ships', feedback: 'No camera is involved; underwater, sound travels much farther than light.' },
      { id: 'c', label: 'The GPS position of vessels', feedback: 'Position comes from other systems (such as AIS radio). A hydrophone only hears sound.' },
    ],
  },
  {
    q: 'What does a spectrogram show?',
    options: [
      { id: 'a', label: 'Which frequencies are present, and how they change over time', correct: true, feedback: 'Right: time on the horizontal axis, frequency on the vertical, color for energy.' },
      { id: 'b', label: 'Only how loud the recording is', feedback: 'Loudness alone is one number per moment; a spectrogram splits it by frequency.' },
      { id: 'c', label: 'Where the vessel is', feedback: 'One hydrophone cannot locate a vessel; the spectrogram describes the sound itself.' },
    ],
  },
  {
    q: 'What information does the CNN use to decide whether a vessel is present?',
    options: [
      { id: 'a', label: 'Patterns in the spectrogram', correct: true, feedback: 'Right: it learns which time-frequency patterns go with vessels.' },
      { id: 'b', label: 'The recording file name', feedback: 'The model only receives the audio; file names are never part of its input.' },
      { id: 'c', label: 'The station’s location', feedback: 'Location is not an input. That is why stations in different places can share one model.' },
    ],
  },
  {
    q: 'What do stations share in federated learning?',
    options: [
      { id: 'a', label: 'Model parameters (updates)', correct: true, feedback: 'Right: only the numbers inside the model travel, never the recordings.' },
      { id: 'b', label: 'Their raw audio recordings', feedback: 'That would be centralized learning: federated learning keeps the recordings local.' },
      { id: 'c', label: 'Nothing at all', feedback: 'Then there would be no shared model. Parameters are sent every round.' },
    ],
    explanation: 'Note: parameters can still leak some information about the data, so real systems add protections such as secure aggregation.',
  },
  {
    q: 'Why might listening stations collect different kinds of data?',
    options: [
      { id: 'a', label: 'They are in different places and record at different times, so they hear different vessels and noise', correct: true, feedback: 'Right. This is called non-IID data, and you will measure its effect at the Intermediate level.' },
      { id: 'b', label: 'Because the server tells them what to record', feedback: 'The server only coordinates training; each station records whatever passes by.' },
      { id: 'c', label: 'They don’t: every station always hears the same thing', feedback: 'Real stations almost never see identical data. In our dataset, recordings from different days contain different vessels.' },
    ],
  },
  {
    q: 'What is the global model for?',
    options: [
      { id: 'a', label: 'It combines what all stations learned and is sent back to each of them', correct: true, feedback: 'Right: each station then benefits from vessels it never heard itself.' },
      { id: 'b', label: 'It stores everyone’s recordings', feedback: 'The global model holds parameters, not recordings.' },
      { id: 'c', label: 'It replaces the stations', feedback: 'The stations keep listening and training; the global model is shared with them.' },
    ],
  },
];

export function BeginnerLevel({ setLevel, experiments }: { setLevel: (l: LearningLevel) => void; experiments?: ExperimentsResult }) {
  const spec = useSpectrogramResult('ac.spec.basic');
  return (
    <>
      <LevelIntro
        level="beginner"
        objectives={[
          'Explain how underwater acoustic signals are recorded.',
          'Read a basic spectrogram.',
          'Describe how a CNN recognizes patterns in sound.',
          'Explain how federated learning combines models without sharing recordings.',
        ]}
      >
        <p>
          Underwater, sound travels far and fast. <Term def="An underwater microphone.">Hydrophones</Term> record the noise of passing vessels, marine life and weather, and a machine learning model can learn to recognize vessels in those recordings. But each listening station hears different vessels and conditions, and sending hours of audio to one place is costly or not allowed.{' '}
          <Term def="Training one shared model across many devices without collecting their raw data.">Federated learning</Term> lets the stations train one shared model while their recordings stay local.
        </p>
      </LevelIntro>

      <LearningCard id="b1" n="B1" title="Why listen underwater?" objective="Understand the problem and why stations hear different things." actions={<DevButton content={conceptDev('Underwater listening stations', ['QiandaoEar22: hydrophone recordings from Qiandao Lake, China (Du & Hong, 2024)', 'Recorded at 52.7 kHz; resampled to 32 kHz for the model', 'In this project, 3 stations are simulated by splitting the training recordings', 'React + FastAPI web app; training offline in PyTorch'])} />}>
        <DomainScene />
        <Provenance source="Illustrative example" computation="Static" note="select a part of the scene" />
        <Takeaway>Different listening stations collect different information about their surroundings. Federated learning lets them benefit from one another’s knowledge.</Takeaway>
      </LearningCard>

      <LearningCard
        id="b2"
        n="B2"
        title="From sound to a shared model"
        objective="Follow the whole pipeline, step by step."
        actions={<DevButton content={conceptDev('End-to-end pipeline', ['Hydrophone WAV (QiandaoEar22)', 'Resample to 32 kHz, 3 s windows (dataset.py)', 'PANN MobileNetV2 with built-in log-Mel front end (model.py)', 'Local training per station (fedavg.local_update)', 'Weighted averaging on the server (fedavg.average_states)', 'Global model evaluated on validation every round; test once at the end'], { code: [{ label: 'One FedAvg round per station', path: 'training/acoustics/fedavg.py', symbol: 'local_update' }] })} />}
      >
        <Pipeline params={experiments?.model.total_parameters} />
        <Takeaway>Listening stations share model updates, not their original audio recordings.</Takeaway>
      </LearningCard>

      <LearningCard id="b3" n="B3" title="What does the model hear?" objective="See how audio is represented as a spectrogram." actions={<DevButton content={spectrogramDev('Spectrogram (PANN default)', PANN_DEFAULT, spec)} />}>
        <p className="small">
          A <Term def="A picture of sound: time left to right, frequency bottom to top, color for energy.">spectrogram</Term> is a picture of sound. Time runs left to
          right, frequency (pitch) runs bottom to top, and color shows energy: dark purple is quiet, yellow is loud (see the scale under the picture). The CNN learns from this picture.
        </p>
        <SpectrogramPanel variant="basic" settingsKey="ac.spec.basicSettings" resultKey="ac.spec.basic" />
        <Notice>
          Compare the two recordings. Vessel recordings often show <strong>steady horizontal bands</strong>: tones from engines and propellers that last the whole
          clip. Background noise is more even. Not every vessel looks the same, though: far or quiet boats can be hard to see, which is why the model learns from
          thousands of examples.
        </Notice>
        <Quiz
          question="Quick check: what does the CNN look at?"
          options={[
            { id: 'geo', label: 'The geographic location of the station', feedback: 'Location is never given to the model.' },
            { id: 'spec', label: 'Patterns in the spectrogram', correct: true, feedback: 'Right: the spectrogram image is the model’s whole input.' },
            { id: 'name', label: 'The recording file name', feedback: 'The model never sees file names, only audio.' },
          ]}
        />
        <Takeaway>CNNs can recognize meaningful patterns in the time-frequency picture of underwater sound.</Takeaway>
      </LearningCard>

      <LearningCard id="b4" n="B4" title="How does a CNN learn?" objective="Understand filters, feature maps and classification." actions={<DevButton content={cnnDev(experiments)} />}>
        <CnnStages model={experiments?.model} />
        <Takeaway>A CNN learns useful sound patterns from examples, instead of relying on hand-written rules for every vessel type.</Takeaway>
      </LearningCard>

      <LearningCard
        id="b5"
        n="B5"
        title="How do stations collaborate?"
        objective="Watch one round of federated learning."
        actions={<DevButton content={conceptDev('One federated round', ['Server: global state dict (fedavg.run_train)', 'Each station: load_state_dict(global), fresh AdamW, local epochs (fedavg.local_update)', 'Station → server: full float32 state dict (≈18 MB)', 'Server: average_states(states, sizes)', 'Server: evaluate the global model on validation, keep the best round'], { code: [{ label: 'Local update', path: 'training/acoustics/fedavg.py', symbol: 'local_update' }, { label: 'Server average', path: 'training/acoustics/fedavg.py', symbol: 'average_states' }] })} />}
      >
        <RoundAnimation />
        <p className="small">
          Stations can hold different amounts and kinds of data. A station with more recordings counts for more when the server averages; you will calculate exactly how much at the Intermediate level.
        </p>
        <Takeaway>Federated learning lets stations improve one shared model together without collecting their raw recordings in one place.</Takeaway>
      </LearningCard>

      <LearningCard id="b6" n="B6" title="Check your understanding" objective="Six questions with explanations. Try again as often as you like." actions={<DevButton content={conceptDev('Knowledge check', ['Each question maps to a Beginner objective (Remember / Understand)', 'Answers are checked in the browser; nothing is sent or stored'])} />}>
        {QUIZ.map((q) => (
          <Quiz key={q.q} question={q.q} options={q.options} explanation={q.explanation} />
        ))}
      </LearningCard>

      <LevelFooter
        level="beginner"
        setLevel={setLevel}
        message={
          <>
            <strong>You’ve completed the foundations!</strong>
            <p className="small">You now understand how underwater recordings become model knowledge shared across listening stations. Next, explore how different settings and data distributions affect federated learning, with real measured results.</p>
          </>
        }
      />
    </>
  );
}
