import { useEffect, useMemo, useRef } from 'react';
import { formatInt, formatNumber } from '../../components/format';
import type { SpectrogramResult } from './types';

/**
 * Viridis: quiet = dark purple, loud = yellow. Perceptually uniform, readable with
 * color blindness, and still ordered light-to-dark when printed in grayscale.
 * Nine stops of the matplotlib colormap, interpolated linearly. `t` is 0..1.
 */
const VIRIDIS: [number, number, number][] = [
  [68, 1, 84],
  [72, 40, 120],
  [62, 73, 137],
  [49, 104, 142],
  [38, 130, 142],
  [31, 158, 137],
  [53, 183, 121],
  [110, 206, 88],
  [253, 231, 37],
];

function shadeRgb(t: number): [number, number, number] {
  const x = Math.min(1, Math.max(0, t)) * (VIRIDIS.length - 1);
  const i = Math.min(VIRIDIS.length - 2, Math.floor(x));
  const f = x - i;
  return VIRIDIS[i].map((c, k) => Math.round(c + (VIRIDIS[i + 1][k] - c) * f)) as [number, number, number];
}

const RAMP = Array.from({ length: 256 }, (_, i) => shadeRgb(i / 255));
const FREQ_TICKS_HZ = [50, 100, 200, 500, 1000, 2000, 4000, 8000, 14000];
const MIN_TICK_GAP = 0.09; // fraction of the axis between labels, so they never overlap
const QUIET_PERCENTILE = 0.02; // colors span this percentile up to the loudest cell

/**
 * dB range the colors span: the clip's 2nd percentile up to its loudest cell.
 * Real recordings use only part of the backend's 80 dB display range, so a fixed
 * range would render them mostly mid-gray. Display only; the legend shows the values.
 */
function colorRange(db: number[][], dbMax: number): [number, number] {
  const values = db.flat().sort((a, b) => a - b);
  const low = values[Math.floor(QUIET_PERCENTILE * (values.length - 1))] ?? dbMax - 1;
  return [low, Math.max(dbMax, low + 1)];
}

/**
 * "Above background" view: dB above the typical lake background in each band, on one
 * fixed scale for every clip, so quiet background stays dark and a vessel stands out.
 */
export const BACKGROUND_SCALE_DB = 30;
export type SpectrogramView = 'level' | 'background';

function hzLabel(hz: number) {
  return hz >= 1000 ? `${formatNumber(hz / 1000, 1)}k` : String(hz);
}

/** Where `hz` sits on the Mel axis (0 = bottom, 1 = top), interpolating between band centers. */
function melAxisPosition(hz: number, centers: number[]): number | null {
  const n = centers.length;
  if (n < 2 || hz < centers[0] || hz > centers[n - 1]) return null;
  let i = 0;
  while (i < n - 2 && centers[i + 1] < hz) i++;
  const frac = (hz - centers[i]) / (centers[i + 1] - centers[i]);
  return (i + frac + 0.5) / n;
}

/**
 * Log-Mel spectrogram drawn on a canvas, one pixel per (frame, Mel band) cell and
 * scaled up without smoothing. Axes are positioned HTML so text stays crisp.
 */
export function SpectrogramChart({ result, dimmed = false, view = 'level' }: { result: SpectrogramResult; dimmed?: boolean; view?: SpectrogramView }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const { spectrogram_db: raw, frames, mel_bins: bins, db_max, mel_center_hz, frame_seconds, background_db } = result;
  const excess = view === 'background' && background_db?.length === bins;
  const db = useMemo(() => (excess ? raw.map((row, m) => row.map((v) => v - background_db![m])) : raw), [raw, excess, background_db]);
  const [quietDb, loudDb] = useMemo<[number, number]>(() => (excess ? [0, BACKGROUND_SCALE_DB] : colorRange(raw, db_max)), [raw, db_max, excess]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx) return;
    canvas.width = frames;
    canvas.height = bins;
    const image = ctx.createImageData(frames, bins);
    const range = loudDb - quietDb;
    for (let m = 0; m < bins; m++) {
      const row = db[m];
      const y = bins - 1 - m; // low frequencies at the bottom
      for (let t = 0; t < frames; t++) {
        const level = Math.min(255, Math.max(0, Math.round(((row[t] - quietDb) / range) * 255)));
        const [r, g, b] = RAMP[level];
        const o = (y * frames + t) * 4;
        image.data[o] = r;
        image.data[o + 1] = g;
        image.data[o + 2] = b;
        image.data[o + 3] = 255;
      }
    }
    ctx.putImageData(image, 0, 0);
  }, [db, frames, bins, quietDb, loudDb]);

  const duration = frames * frame_seconds;
  const timeTicks = Array.from({ length: Math.floor(duration) + 1 }, (_, s) => s);
  const freqTicks: { hz: number; pos: number }[] = [];
  for (const hz of FREQ_TICKS_HZ) {
    const pos = melAxisPosition(hz, mel_center_hz);
    if (pos !== null && (!freqTicks.length || pos - freqTicks[freqTicks.length - 1].pos >= MIN_TICK_GAP)) freqTicks.push({ hz, pos });
  }
  const lowHz = Math.round(mel_center_hz[0]);
  const highHz = Math.round(mel_center_hz[mel_center_hz.length - 1]);

  return (
    <figure style={{ margin: 0, display: 'flex', flexDirection: 'column', gap: 'var(--space-3)', opacity: dimmed ? 0.55 : 1, transition: 'opacity 120ms' }}>
      <div style={{ display: 'grid', gridTemplateColumns: '3rem minmax(0, 1fr)', gridTemplateRows: 'auto 15rem auto auto', columnGap: 'var(--space-2)' }}>
        <span />
        <span className="small muted">Frequency (Hz, Mel-spaced)</span>
        <div style={{ position: 'relative' }} aria-hidden>
          {freqTicks.map((t) => (
            <span key={t.hz} className="small muted" style={{ position: 'absolute', right: 0, bottom: `${t.pos * 100}%`, transform: 'translateY(50%)', lineHeight: 1 }}>
              {hzLabel(t.hz)}
            </span>
          ))}
        </div>
        <canvas
          ref={canvasRef}
          role="img"
          aria-label={
            excess
              ? `Log-Mel spectrogram compared with typical lake background: ${formatInt(frames)} time frames by ${bins} Mel bands, ${formatNumber(duration, 1)} seconds from ${lowHz} to ${highHz} hertz, dark purple at or below background, yellow ${BACKGROUND_SCALE_DB} dB or more above it.`
              : `Log-Mel spectrogram: ${formatInt(frames)} time frames by ${bins} Mel bands, ${formatNumber(duration, 1)} seconds from ${lowHz} to ${highHz} hertz, colored from dark purple at ${formatNumber(quietDb, 0)} dB to yellow at ${formatNumber(loudDb, 0)} dB.`
          }
          style={{ width: '100%', height: '100%', imageRendering: 'pixelated', border: '1px solid var(--color-border-strong)', borderRadius: 4, background: 'var(--color-surface)' }}
        />
        <span />
        <div style={{ position: 'relative', height: '1.75rem' }} aria-hidden>
          {timeTicks.map((s) => (
            <span key={s} className="small muted" style={{ position: 'absolute', left: `${(s / duration) * 100}%`, top: 'var(--space-1)', transform: s === 0 ? 'none' : 'translateX(-50%)' }}>
              {s}
            </span>
          ))}
        </div>
        <span />
        <span className="small muted" style={{ textAlign: 'center' }}>
          Time (s)
        </span>
      </div>
      <figcaption className="small" style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)', flexWrap: 'wrap' }}>
        <span className="muted">{excess ? 'At or below background' : `Quiet · ${formatNumber(quietDb, 0)} dB or less`}</span>
        <span
          aria-hidden
          style={{
            display: 'inline-block',
            width: '7.5rem',
            height: '0.75rem',
            border: '1px solid var(--color-border)',
            borderRadius: 3,
            background: `linear-gradient(to right, ${VIRIDIS.map((c) => `rgb(${c.join(',')})`).join(', ')})`,
          }}
        />
        <span className="muted">{excess ? `${BACKGROUND_SCALE_DB}+ dB above background` : `Loud · ${formatNumber(loudDb, 0)} dB`}</span>
      </figcaption>
    </figure>
  );
}

export const CLASS_COLORS = ['var(--color-ink)', 'var(--color-chart-gray)', 'var(--color-yellow)', 'var(--color-orange)'];
const CLASS_TEXT = ['var(--color-surface)', 'var(--color-ink)', 'var(--color-ink)', 'var(--color-ink)'];

/** Horizontal stacked bars: one bar per client, segments per vessel class. */
export function StackedBars({ clients, classes, counts }: { clients: string[]; classes: string[]; counts: number[][] }) {
  const max = Math.max(...counts.map((row) => row.reduce((a, b) => a + b, 0)));
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-4)' }}>
      <ul className="legend" aria-label="Vessel classes">
        {classes.map((c, i) => (
          <li key={c}>
            <span className="swatch" style={{ background: CLASS_COLORS[i], border: '1px solid var(--color-ink)' }} />
            {c}
          </li>
        ))}
      </ul>
      {clients.map((name, ci) => {
        const row = counts[ci];
        const total = row.reduce((a, b) => a + b, 0);
        return (
          <div key={name} className="meter">
            <div className="meter-head">
              <strong>{name}</strong>
              <span>{formatInt(total)} samples</span>
            </div>
            <div style={{ display: 'flex', width: `${(total / max) * 100}%`, minWidth: '2rem', gap: 2 }} role="img" aria-label={`${name}: ${classes.map((c, i) => `${c} ${row[i]}`).join(', ')}`}>
              {row.map((v, i) =>
                v > 0 ? (
                  <span
                    key={classes[i]}
                    title={`${classes[i]}: ${v}`}
                    style={{
                      flex: v,
                      minHeight: '1.75rem',
                      background: CLASS_COLORS[i],
                      color: CLASS_TEXT[i],
                      border: '1px solid var(--color-ink)',
                      borderRadius: 4,
                      fontSize: 'var(--text-small)',
                      lineHeight: '1.6rem',
                      textAlign: 'center',
                      overflow: 'hidden',
                      whiteSpace: 'nowrap',
                    }}
                  >
                    {v / total >= 0.12 ? v : ''}
                  </span>
                ) : null,
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
}
