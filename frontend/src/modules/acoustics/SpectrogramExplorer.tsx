import { useEffect, useId, useMemo, useRef, type ReactNode } from 'react';
import { useModuleState } from '../../app/AppStateContext';
import { Details } from '../../components/Details';
import { formatInt, formatNumber } from '../../components/format';
import { StatGrid } from '../../components/Results';
import { ApiErrorState, LoadingState, StatusMessage } from '../../components/StatusMessage';
import { useApiAction, type ActionState } from '../../hooks/useApiAction';
import { getSpectrogram, listClips } from './api';
import { BACKGROUND_SCALE_DB, SpectrogramChart, type SpectrogramView } from './Charts';
import { FFT_SIZES, LIMITS, PANN_DEFAULT, PRESETS, SAMPLE_RATES, clampSettings, matchPreset, sameSettings } from './presets';
import { Provenance } from './shared/Learning';
import type { ClipCategory, ClipInfo, ClipList, SpectrogramInput, SpectrogramResponse, SpectrogramSettings } from './types';

export const SYNTHETIC = 'synthetic';
const SLIDER_DEBOUNCE_MS = 250;

/** Shared by every level, so the chosen recording carries over. */
export const SELECTION_KEY = 'ac.spec.selection';

const CATEGORY_LABELS: Record<ClipCategory, string> = {
  speedboat_target: 'Speedboat present',
  speedboat_other: 'Other vessels, no speedboat',
  noise: 'Background noise, no vessel',
  test_vessel: 'Vessel present',
  test_noise: 'Background noise, no vessel',
};

const isVessel = (c: ClipInfo) => c.category === 'speedboat_target' || c.category === 'test_vessel';
const isNoise = (c: ClipInfo) => c.category === 'noise' || c.category === 'test_noise';

/** What each trained model said about one curated test window (measured, from its test evaluation). */
function ModelVerdicts({ clip, runs }: { clip: ClipInfo; runs: NonNullable<ClipList['runs']> }) {
  if (!clip.scores?.length) return null;
  const truth = isVessel(clip);
  return (
    <div className="table-scroll">
      <table className="result-table">
        <caption className="small" style={{ textAlign: 'left', fontWeight: 600 }}>
          What the trained models said about this window (label: {truth ? 'vessel' : 'no vessel'})
        </caption>
        <thead>
          <tr>
            <th scope="col">Model</th>
            <th scope="col" className="num">Vessel score</th>
            <th scope="col" className="num">Threshold</th>
            <th scope="col">Verdict</th>
          </tr>
        </thead>
        <tbody>
          {clip.scores.map((s) => {
            const run = runs.find((r) => r.id === s.run);
            if (!run) return null;
            const says = s.score >= run.threshold;
            return (
              <tr key={s.run}>
                <th scope="row">{run.label}</th>
                <td className="num">{s.score.toFixed(3)}</td>
                <td className="num">{run.threshold.toFixed(3)}</td>
                <td>
                  {says ? 'vessel' : 'no vessel'} {says === truth ? '✓ correct' : '✗ wrong'}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

/**
 * - basic:    two buttons (vessel / background), PANN default only (Beginner)
 * - presets:  any recording, preset buttons (Intermediate)
 * - full:     presets plus every setting (Advanced)
 * - baseline: PANN default, no controls, follows the shared recording (Advanced comparison)
 */
export type ExplorerVariant = 'basic' | 'presets' | 'full' | 'baseline';

function sameInput(a: SpectrogramInput, b: SpectrogramInput) {
  return a.source === b.source && a.clip_id === b.clip_id && sameSettings(a, b);
}

function RangeField({ label, value, unit, min, max, step, onChange }: { label: string; value: number; unit: string; min: number; max: number; step: number; onChange: (v: number) => void }) {
  const id = useId();
  return (
    <div className="field">
      <label className="field-label" htmlFor={id}>
        <span>{label}</span>
        <span className="field-unit">
          {formatInt(value)} {unit}
        </span>
      </label>
      <input id={id} type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} style={{ accentColor: 'var(--color-ink)', width: '100%' }} />
    </div>
  );
}

function SelectField({ label, value, options, onChange, children }: { label: string; value: number; options: number[]; onChange: (v: number) => void; children?: ReactNode }) {
  const id = useId();
  return (
    <div className="field">
      <label className="field-label" htmlFor={id}>
        {label}
      </label>
      <select id={id} className="select" value={value} onChange={(e) => onChange(Number(e.target.value))}>
        {options.map((o) => (
          <option key={o} value={o}>
            {formatInt(o)}
          </option>
        ))}
      </select>
      {children}
    </div>
  );
}

/** Read another panel's last spectrogram response (for Developer View and comparisons). */
export function useSpectrogramResult(resultKey: string) {
  const [state] = useModuleState<ActionState<SpectrogramResponse>>(resultKey, { status: 'idle' });
  return 'data' in state ? state.data : undefined;
}

export function useSpectrogramSettings(settingsKey: string) {
  return useModuleState<SpectrogramSettings>(settingsKey, PANN_DEFAULT);
}

/**
 * Pick a real QiandaoEar22 clip (or the synthetic signal) and settings; the backend
 * computes the log-Mel spectrogram live for those exact settings.
 */
export function SpectrogramPanel({
  variant,
  settingsKey,
  resultKey,
  layout = 'workbench',
}: {
  variant: ExplorerVariant;
  settingsKey: string;
  resultKey: string;
  layout?: 'workbench' | 'stacked';
}) {
  const [selection, setSelection] = useModuleState<string>(SELECTION_KEY, ''); // '' = not chosen yet
  const [stored, setSettings] = useSpectrogramSettings(settingsKey);
  const fixed = variant === 'basic' || variant === 'baseline';
  const settings = fixed ? PANN_DEFAULT : stored;
  const clips = useApiAction('ac.spec.clips', listClips);
  const spec = useApiAction(resultKey, getSpectrogram);
  const immediateRef = useRef(true);

  const runClips = clips.run;
  useEffect(() => {
    if (clips.state.status === 'idle') void runClips(undefined);
  }, [clips.state.status, runClips]);

  // Default: the first speedboat recording when the dataset is on the server, else the synthetic signal.
  const clipList = clips.data;
  useEffect(() => {
    if (selection || !clipList) return;
    const first = clipList.clips.find(isVessel) ?? clipList.clips[0];
    setSelection(first ? first.id : SYNTHETIC);
  }, [clipList, selection, setSelection]);

  const input = useMemo<SpectrogramInput | null>(() => {
    if (!selection) return null;
    const recording = selection !== SYNTHETIC;
    return { source: recording ? 'recording' : 'synthetic', clip_id: recording ? selection : null, ...settings };
  }, [selection, settings]);

  // Fetch whenever the inputs change: right away for clip and preset choices,
  // after a short pause for sliders so dragging does not send a request per pixel.
  const runSpec = spec.run;
  const current = spec.data;
  useEffect(() => {
    if (!input || (current && sameInput(current.inputs, input))) return;
    const delay = immediateRef.current ? 0 : SLIDER_DEBOUNCE_MS;
    immediateRef.current = false;
    const timer = window.setTimeout(() => void runSpec(input), delay);
    return () => window.clearTimeout(timer);
    // `current` is deliberately left out: a new result must not trigger another request.
  }, [input, runSpec]);

  const choose = (next: SpectrogramSettings) => {
    immediateRef.current = true;
    setSettings(next);
  };
  const adjust = (patch: Partial<SpectrogramSettings>) => setSettings((s) => clampSettings({ ...s, ...patch }));
  const pick = (id: string) => {
    immediateRef.current = true;
    setSelection(id);
  };

  const preset = matchPreset(settings);
  const grouped = useMemo(() => {
    const groups = new Map<string, ClipInfo[]>();
    for (const c of clipList?.clips ?? []) {
      const g = c.group ?? CATEGORY_LABELS[c.category];
      groups.set(g, [...(groups.get(g) ?? []), c]);
    }
    return groups;
  }, [clipList]);

  const result = current?.results;
  const loading = spec.state.status === 'loading';
  // One view everywhere: dB above the typical lake background. The synthetic signal has no background, so it shows plain loudness.
  const shownView: SpectrogramView = result?.background_db ? 'background' : 'level';
  const hopMax = Math.min(LIMITS.hop.max, settings.n_fft);
  const fmaxMax = Math.min(LIMITS.fmax.max, settings.sample_rate_hz / 2);
  const vesselClip = clipList?.clips.find(isVessel);
  const noiseClip = clipList?.clips.find(isNoise);
  const selectedClip = clipList?.clips.find((c) => c.id === selection);
  const testSet = clipList?.clip_set === 'test';

  const controls = (
    <div className="form">
      {variant === 'basic' ? (
        <div className="field">
          <span className="field-label">Recording</span>
          <div className="segmented" role="group" aria-label="Recording">
            <button type="button" aria-pressed={!!selectedClip && isVessel(selectedClip)} disabled={!vesselClip} onClick={() => vesselClip && pick(vesselClip.id)}>
              Vessel present
            </button>
            <button type="button" aria-pressed={!!selectedClip && isNoise(selectedClip)} disabled={!noiseClip} onClick={() => noiseClip && pick(noiseClip.id)}>
              Background noise
            </button>
          </div>
          {clipList && !clipList.dataset_found && (
            <span className="field-hint">The recordings are not on this server, so only a synthetic engine signal is shown.</span>
          )}
        </div>
      ) : variant !== 'baseline' ? (
        <div className="field">
          <label className="field-label" htmlFor={`${resultKey}-clip`}>
            Recording
          </label>
          <select id={`${resultKey}-clip`} className="select" value={selection} disabled={!clipList} onChange={(e) => pick(e.target.value)}>
            {!selection && <option value="">{clips.state.status === 'error' ? 'Clips unavailable' : 'Loading clips…'}</option>}
            <option value={SYNTHETIC}>Synthetic engine and propeller signal (not a recording)</option>
            {[...grouped].map(([category, list]) => (
              <optgroup key={category} label={category}>
                {list.map((c) => (
                  <option key={c.id} value={c.id}>
                    {isNoise(c) || testSet ? c.label : `${c.label} · recording ${c.recording_id}`}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
          {testSet && (
            <span className="field-hint">
              {clipList.clips.length} windows from the <strong>test split</strong>: none was used to train or choose a model.
              {selectedClip?.note && <> This one: {selectedClip.note}.</>}
            </span>
          )}
          {clipList && !clipList.dataset_found && (
            <span className="field-hint">
              Only the synthetic signal is available. Real QiandaoEar22 recordings appear here when the dataset is downloaded on the server, in <code>{clipList.folder_hint}</code>.
            </span>
          )}
        </div>
      ) : (
        <p className="small muted">The PANN default settings: the same input the pretrained model receives. It shows the recording you choose in Your design below.</p>
      )}

      {(variant === 'presets' || variant === 'full') && (
        <div className="field">
          <span className="field-label">Preset</span>
          <div className="segmented" role="group" aria-label="Spectrogram preset" style={{ flexWrap: 'wrap' }}>
            {PRESETS.map((p) => (
              <button key={p.id} type="button" aria-pressed={preset?.id === p.id} onClick={() => choose(p.settings)}>
                {p.label}
              </button>
            ))}
          </div>
          <span className="field-hint">
            <strong>What changed? </strong>
            {preset ? preset.teaches : 'Custom settings.'}
          </span>
        </div>
      )}

      {variant === 'full' && (
        <Details summary="Set each value yourself" defaultOpen>
          <div className="form">
            <SelectField label="Sample rate (Hz)" value={settings.sample_rate_hz} options={SAMPLE_RATES} onChange={(v) => adjust({ sample_rate_hz: v as SpectrogramSettings['sample_rate_hz'] })}>
              <span className="field-hint">The pretrained PANN model expects 32 kHz.</span>
            </SelectField>
            <SelectField label="FFT window (samples)" value={settings.n_fft} options={FFT_SIZES} onChange={(v) => adjust({ n_fft: v as SpectrogramSettings['n_fft'] })}>
              <span className="field-hint">{formatNumber((settings.n_fft / settings.sample_rate_hz) * 1000, 0)} ms per window: longer means sharper frequency, blurrier time.</span>
            </SelectField>
            <RangeField label="Hop between frames" unit="samples" value={settings.hop_length} min={LIMITS.hop.min} max={hopMax} step={LIMITS.hop.step} onChange={(v) => adjust({ hop_length: v })} />
            <RangeField label="Mel bands" unit="bands" value={settings.n_mels} min={LIMITS.mels.min} max={LIMITS.mels.max} step={LIMITS.mels.step} onChange={(v) => adjust({ n_mels: v })} />
            <RangeField label="Lowest frequency" unit="Hz" value={settings.fmin_hz} min={LIMITS.fmin.min} max={Math.min(LIMITS.fmin.max, settings.fmax_hz - 100)} step={LIMITS.fmin.step} onChange={(v) => adjust({ fmin_hz: v })} />
            <RangeField label="Highest frequency" unit="Hz" value={settings.fmax_hz} min={LIMITS.fmax.min} max={fmaxMax} step={LIMITS.fmax.step} onChange={(v) => adjust({ fmax_hz: v })} />
            <span className="field-hint">
              The hop can't exceed the FFT window, and the highest frequency can't exceed half the sample rate. The controls keep you inside those rules, and the server checks again.
            </span>
          </div>
        </Details>
      )}

      {(variant === 'presets' || variant === 'full') && (
        <div>
          <button type="button" className="btn btn-secondary" onClick={() => choose(PANN_DEFAULT)} disabled={sameSettings(settings, PANN_DEFAULT)}>
            Reset to PANN default
          </button>
        </div>
      )}
    </div>
  );

  const view = (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-3)', minWidth: 0 }}>
      {clips.state.status === 'error' && <ApiErrorState error={clips.state.error} onRetry={() => void runClips(undefined)} />}
      {spec.state.status === 'error' && <ApiErrorState error={spec.state.error} onRetry={input ? () => void runSpec(input) : undefined} />}
      {!result && (loading || clips.state.status === 'loading') && <LoadingState label="Computing spectrogram…" />}
      {result && current && (
        <>
          <p className="small" style={{ fontWeight: 600 }}>
            {result.source_label}
            {result.recording_id && <span className="muted" style={{ fontWeight: 400 }}> · recording {result.recording_id}</span>}
          </p>
          <SpectrogramChart result={result} dimmed={loading} view={shownView} />
          {shownView === 'background' && (
            <p className="small muted">
              Color shows how far each frequency band rises above a quiet lake: its typical level in {result.background_clips} background recordings with no vessel. Dark means
              no louder than background; yellow means {BACKGROUND_SCALE_DB} dB or more above it. The model receives the same picture without this comparison.
            </p>
          )}
          <Provenance source={current.mode === 'measured' ? 'QiandaoEar22' : 'Synthetic signal'} computation="Live" note={`server time ${formatNumber(result.timings.total_ms, 0)} ms`} />
          {result.empty_mel_filters > 0 && (
            <StatusMessage tone="warning" title={`${result.empty_mel_filters} Mel bands are empty`}>
              The FFT is too coarse for this many narrow low-frequency bands, so some rows stay blank. Try a larger FFT size or fewer Mel bands.
            </StatusMessage>
          )}
          {variant !== 'basic' && variant !== 'baseline' && selectedClip && clipList?.runs && <ModelVerdicts clip={selectedClip} runs={clipList.runs} />}
          {variant !== 'basic' && (
            <StatGrid
              stats={[
                { label: 'Model input size', value: `${result.mel_bins} × ${formatInt(result.frames)}`, note: 'Mel bands × time frames' },
                { label: 'Sample rate', value: `${formatNumber(current.inputs.sample_rate_hz / 1000, 0)} kHz`, note: `recorded at ${formatNumber(result.original_sample_rate_hz / 1000, 1)} kHz` },
                { label: 'Frequency range', value: `${formatInt(current.inputs.fmin_hz)}–${formatInt(current.inputs.fmax_hz)} Hz` },
                { label: 'Window length', value: `${formatNumber((current.inputs.n_fft / current.inputs.sample_rate_hz) * 1000, 0)} ms`, note: `a frame every ${formatNumber(result.frame_seconds * 1000, 0)} ms` },
                { label: 'Frequency step', value: `${formatNumber(current.inputs.sample_rate_hz / current.inputs.n_fft, 1)} Hz`, note: 'between FFT bins' },
                { label: 'Server time', value: `${formatNumber(result.timings.total_ms, 0)} ms`, note: 'read, resample, STFT, Mel' },
              ]}
            />
          )}
        </>
      )}
    </div>
  );

  if (layout === 'stacked') {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-4)', minWidth: 0 }}>
        {controls}
        {view}
      </div>
    );
  }
  return (
    <div className="workbench">
      {controls}
      {view}
    </div>
  );
}
