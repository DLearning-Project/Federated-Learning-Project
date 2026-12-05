import type { ExperimentsResult, FedAvgResponse, SpectrogramResponse, SpectrogramSettings } from '../types';
import type { DevContent } from './DeveloperView';
import { Tex } from './Learning';

/** Developer View content per card (spec §11 table). Code references are real functions in the repository. */

const SPEC_PIPELINE = [
  'React / TypeScript controls (SpectrogramExplorer.tsx), debounced 250 ms for sliders',
  'POST /api/v1/acoustics/spectrogram (FastAPI router.py)',
  'Pydantic validation (schemas.py: hop ≤ FFT, fmax ≤ Nyquist, fmin < fmax)',
  'Read 3 s of the WAV file and resample to 16 or 32 kHz (dsp.read_wav, dsp.fft_resample)',
  'Power STFT with a Hann window (dsp.power_spectrogram)',
  'Mel filterbank projection (dsp.mel_filterbank)',
  'Log scaling to dB (dsp.log_mel_db)',
  'JSON response in the shared envelope (mode, inputs, results, units, assumptions)',
  'Canvas heatmap rendering in the browser (Charts.tsx SpectrogramChart)',
];

export function spectrogramDev(title: string, settings: SpectrogramSettings, response?: SpectrogramResponse): DevContent {
  const r = response?.results;
  return {
    title,
    code: [
      { label: 'Power spectrogram (STFT)', path: 'backend/app/modules/acoustics/dsp.py', symbol: 'power_spectrogram' },
      { label: 'Mel filterbank', path: 'backend/app/modules/acoustics/dsp.py', symbol: 'mel_filterbank' },
      { label: 'Log-Mel in dB', path: 'backend/app/modules/acoustics/dsp.py', symbol: 'log_mel_db' },
      { label: 'Request handler', path: 'backend/app/modules/acoustics/service.py', symbol: 'spectrogram' },
      { label: 'Input validation', path: 'backend/app/modules/acoustics/schemas.py', symbol: 'SpectrogramInput' },
      { label: 'Presets', path: 'frontend/src/modules/acoustics/presets.ts', symbol: 'PRESETS' },
    ],
    math: (
      <>
        <p>Short-time Fourier transform of frame m (window w of length N = {settings.n_fft}, hop H = {settings.hop_length}):</p>
        <Tex block tex={`X[m,k]=\\sum_{n=0}^{${settings.n_fft - 1}} x[n+${settings.hop_length}m]\\,w[n]\\,e^{-2\\pi i kn/${settings.n_fft}}`} />
        <p>Power, then {settings.n_mels} triangular Mel filters between {settings.fmin_hz} and {settings.fmax_hz} Hz:</p>
        <Tex block tex={`P[m,k]=|X[m,k]|^2,\\qquad S[m,b]=\\sum_k F_b[k]\\,P[m,k],\\quad b=1,\\dots,${settings.n_mels}`} />
        <p>Log scaling (what the image shows):</p>
        <Tex block tex={`S_{\\mathrm{dB}}[m,b]=10\\log_{10}\\max(S[m,b],\\,10^{-10})`} />
        <p>
          Frequency step between FFT bins: <Tex tex={`f_s/N = ${settings.sample_rate_hz}/${settings.n_fft} = ${(settings.sample_rate_hz / settings.n_fft).toFixed(1)}\\ \\text{Hz}`} />. Window length:{' '}
          <Tex tex={`N/f_s = ${((settings.n_fft / settings.sample_rate_hz) * 1000).toFixed(0)}\\ \\text{ms}`} />.
          {r && (
            <>
              {' '}
              Output: <Tex tex={`${r.mel_bins}\\times${r.frames}`} /> (Mel bands × frames).
            </>
          )}
        </p>
      </>
    ),
    data: response
      ? { mode: response.mode, inputs: response.inputs, results: { ...response.results, spectrogram_db: `[${response.results.mel_bins} × ${response.results.frames} matrix omitted]`, mel_center_hz: `[${response.results.mel_center_hz.length} values omitted]` }, units: response.units, assumptions: response.assumptions }
      : { settings },
    dataNote: 'The live request and response for the current picture (the dB matrix itself is omitted).',
    pipeline: SPEC_PIPELINE,
  };
}

export function fedavgDev(response?: FedAvgResponse): DevContent {
  const w = response?.results.weights ?? [];
  const terms = w.map((c, i) => `${c.weight.toFixed(2)}\\,\\theta_${i + 1}`).join(' + ');
  return {
    title: 'FedAvg aggregation',
    code: [
      { label: 'Calculator endpoint (toy vectors)', path: 'backend/app/modules/acoustics/service.py', symbol: 'aggregate' },
      { label: 'Real training: weights n_k / n', path: 'training/acoustics/fedavg.py', symbol: 'aggregation_weights' },
      { label: 'Real training: weighted average of every tensor', path: 'training/acoustics/fedavg.py', symbol: 'average_states' },
    ],
    math: (
      <>
        <Tex block tex={'N=\\sum_k n_k,\\qquad w_k=\\frac{n_k}{N},\\qquad \\theta_{\\mathrm{global}}=\\sum_k w_k\\,\\theta_k'} />
        {w.length > 0 && (
          <>
            <p>With your current numbers:</p>
            <Tex block tex={`N=${w.map((c) => c.sample_count).join('+')}=${response!.results.total_samples}`} />
            <Tex block tex={`\\theta_{\\mathrm{global}}=${terms}`} />
          </>
        )}
        <p>
          In the real training (fedavg.py) θ is every floating-point tensor of PANN MobileNetV2, including BatchNorm running statistics, about 18 MB per station
          per round.
        </p>
      </>
    ),
    data: response ?? { note: 'Press Aggregate to see the request and response.' },
    pipeline: [
      'Sliders and inputs (React)',
      'POST /api/v1/acoustics/aggregate',
      'Pydantic validation (2–10 clients, sample counts ≥ 0)',
      'service.aggregate: weights n_k / N, weighted sum, plain mean for comparison',
      'JSON envelope (mode: illustrative)',
      'Weight bars, vector plot and table',
    ],
  };
}

export function partitionDev(data?: ExperimentsResult): DevContent {
  return {
    title: 'Station data partitions',
    code: [
      { label: 'IID: random windows, stratified by label', path: 'training/acoustics/fedavg.py', symbol: 'partition_iid' },
      { label: 'Non-IID: by recording day', path: 'training/acoustics/fedavg.py', symbol: 'partition_by_day' },
      { label: 'Per-station summary', path: 'training/acoustics/fedavg.py', symbol: 'partition_summary' },
    ],
    data: data ? { rule: data.partition_rule, iid: data.partitions.iid, day: data.partitions.day, split_counts: data.dataset.split_counts } : undefined,
    dataNote: data && (
      <p>
        Only the training split is divided among stations; validation and test stay with the server, and recording sessions never cross train / validation / test ({data.dataset.grouping}).
      </p>
    ),
    pipeline: [
      'split_manifest.csv (recording-grouped train / validation / test)',
      'fedavg.py partitions → results/federated/partitions/{iid,day}.csv + summary.json',
      'export_web.py → backend/app/data/acoustics_experiments.json',
      'GET /api/v1/acoustics/experiments (mode: measured)',
      'Stacked bars and tables in the browser',
    ],
  };
}

export function experimentsDev(data?: ExperimentsResult): DevContent {
  return {
    title: 'Measured training results',
    code: [
      { label: 'One station, one round (local training)', path: 'training/acoustics/fedavg.py', symbol: 'local_update' },
      { label: 'Weighted average (server)', path: 'training/acoustics/fedavg.py', symbol: 'average_states' },
      { label: 'One epoch of training', path: 'training/acoustics/train.py', symbol: 'train_one_epoch' },
      { label: 'Loss: class-weighted binary cross-entropy', path: 'training/acoustics/train.py', symbol: 'weighted_bce' },
      { label: 'Metrics', path: 'training/acoustics/train.py', symbol: 'window_metrics' },
      { label: 'Export for this page', path: 'training/acoustics/export_web.py', symbol: '_curve' },
    ],
    math: (
      <>
        <p>Loss per window (class weight c_y, label smoothing ε = 0.1, target ỹ = y(1−ε) + ε/2):</p>
        <Tex block tex={'\\ell=-c_y\\left[\\tilde y\\log\\sigma(z)+(1-\\tilde y)\\log(1-\\sigma(z))\\right]'} />
        <p>Metrics at the threshold chosen on validation (TP = vessel windows detected):</p>
        <Tex block tex={'\\text{precision}=\\frac{TP}{TP+FP},\\quad \\text{recall}=\\frac{TP}{TP+FN},\\quad F_1=\\frac{2PR}{P+R}'} />
        <Tex block tex={'\\text{accuracy}=\\frac{TP+TN}{n},\\qquad \\text{balanced accuracy}=\\tfrac12\\left(\\frac{TP}{TP+FN}+\\frac{TN}{TN+FP}\\right)'} />
        <p>ROC-AUC: the probability that a random vessel window scores higher than a random background window (threshold-free; 0.5 = chance).</p>
      </>
    ),
    data: data ? { selection_rule: data.selection_rule, limitations: data.limitations, experiments: data.experiments.map(({ curve, ...rest }) => ({ ...rest, curve: `[${curve.length} points]` })) } : undefined,
    dataNote: 'Configuration, selection and the one-time test evaluation of each run (curves omitted here; see the table view under each chart).',
    pipeline: [
      'Offline on an RTX 4060 laptop GPU: train.py (centralized) and fedavg.py (3 simulated stations)',
      'Each run writes results/runs/<run_id>/record.json (every epoch or round)',
      'evaluate.py test: one evaluation of the selected checkpoint on the test split',
      'export_web.py: records → backend/app/data/acoustics_experiments.json',
      'GET /api/v1/acoustics/experiments (cached, about 10 ms)',
      'SVG charts in the browser; nothing is trained on request',
    ],
  };
}

export function cnnDev(data?: ExperimentsResult): DevContent {
  return {
    title: 'PANN MobileNetV2 vessel detector',
    code: [{ label: 'Model definition', path: 'training/acoustics/model.py', symbol: 'VesselDetector' }],
    math: (
      <>
        <p>A 2-D convolution slides a small filter K over the log-Mel image S (frequency × time):</p>
        <Tex block tex={'Y[i,j]=\\sum_{u,v} K[u,v]\\,S[i+u,\\,j+v]+b'} />
        <p>then a non-linearity (ReLU6 in MobileNetV2) and pooling. The last layer gives one number z; the vessel score is</p>
        <Tex block tex={'p(\\text{vessel})=\\sigma(z)=\\frac{1}{1+e^{-z}}'} />
      </>
    ),
    data: data?.model,
    dataNote: 'Measured from the model code: parameter count per block of the network used in every experiment.',
    pipeline: [
      '3 s of audio at 32 kHz (96,000 samples)',
      'Fixed STFT + log-Mel front end inside the model (64 × 301)',
      'MobileNetV2 feature blocks (AudioSet-pretrained)',
      'Pooling over time and frequency',
      'fc1 (1280 → 1024) → dropout → new 1-output head',
      'Sigmoid → vessel score, compared with the threshold chosen on validation',
    ],
  };
}

export function conceptDev(title: string, pipeline: string[], extra?: Partial<DevContent>): DevContent {
  return { title, pipeline, ...extra };
}
