import { useMemo, useRef, useState } from 'react';
import { Details } from '../../../components/Details';
import { formatInt } from '../../../components/format';

/**
 * Charts for measured training results. One y-axis per chart, thin 2px lines,
 * markers on hover, a crosshair tooltip, a legend for 2+ series plus direct end
 * labels, and a table view, so identity never relies on color alone.
 */

export interface LineSeries {
  id: string;
  label: string;
  color: string;
  dashed?: boolean;
  points: { x: number; y: number }[];
  /** A highlighted point, e.g. the selected checkpoint. */
  mark?: { x: number; label: string };
}

const W = 640;
const H = 300;
const M = { top: 16, right: 144, bottom: 44, left: 56 };

function niceTicks(lo: number, hi: number, count = 5): number[] {
  const span = hi - lo || 1;
  const raw = span / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= count) ?? raw;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(Number(v.toFixed(10)));
  return out;
}

export function LineChart({
  series,
  xLabel,
  yLabel,
  yFormat = (v) => v.toFixed(3),
  xFormat = (v) => formatInt(v),
  yDomain,
  caption,
}: {
  series: LineSeries[];
  xLabel: string;
  yLabel: string;
  yFormat?: (v: number) => string;
  xFormat?: (v: number) => string;
  yDomain?: [number, number];
  caption: string;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [hoverX, setHoverX] = useState<number | null>(null);
  const all = series.flatMap((s) => s.points);
  const xs = [...new Set(all.map((p) => p.x))].sort((a, b) => a - b);
  const xMin = Math.min(...xs, 0);
  const xMax = Math.max(...xs, 1);
  const yLo = yDomain ? yDomain[0] : Math.min(...all.map((p) => p.y));
  const yHi = yDomain ? yDomain[1] : Math.max(...all.map((p) => p.y));
  const pad = yDomain ? 0 : (yHi - yLo) * 0.08 || 0.05;
  const y0 = yLo - pad;
  const y1 = yHi + pad;
  const sx = (x: number) => M.left + ((x - xMin) / (xMax - xMin || 1)) * (W - M.left - M.right);
  const sy = (y: number) => H - M.bottom - ((y - y0) / (y1 - y0 || 1)) * (H - M.top - M.bottom);
  const yTicks = useMemo(() => niceTicks(y0, y1), [y0, y1]);
  const xTicks = useMemo(() => niceTicks(xMin, xMax, 8).filter((t) => Number.isInteger(t)), [xMin, xMax]);

  // Direct end labels, nudged apart so they never overlap.
  const ends = series
    .filter((s) => s.points.length)
    .map((s) => ({ s, y: sy(s.points[s.points.length - 1].y) }))
    .sort((a, b) => a.y - b.y);
  const LABEL_GAP = 18; // font size 12 plus line spacing
  for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < LABEL_GAP) ends[i].y = ends[i - 1].y + LABEL_GAP;

  const onMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / rect.width) * W;
    let best = xs[0];
    for (const x of xs) if (Math.abs(sx(x) - px) < Math.abs(sx(best) - px)) best = x;
    setHoverX(best);
  };

  const hoverRows = hoverX === null ? [] : series.map((s) => ({ s, p: s.points.find((p) => p.x === hoverX) })).filter((r) => r.p);
  const tipLeft = hoverX === null ? 0 : (sx(hoverX) / W) * 100;

  return (
    <figure className="ac-chart" ref={ref} style={{ margin: 0 }}>
      {series.length >= 2 && (
        <ul className="ac-legend" aria-label="Series">
          {series.map((s) => (
            <li key={s.id} style={{ color: s.color }}>
              <span className={`ac-key ${s.dashed ? 'dashed' : ''}`} aria-hidden />
              <span style={{ color: 'var(--color-ink)' }}>{s.label}</span>
            </li>
          ))}
        </ul>
      )}
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={caption} onPointerMove={onMove} onPointerLeave={() => setHoverX(null)}>
        <g className="grid">
          {yTicks.map((t) => (
            <line key={t} x1={M.left} x2={W - M.right} y1={sy(t)} y2={sy(t)} />
          ))}
        </g>
        <g className="axis">
          {yTicks.map((t) => (
            <text key={t} x={M.left - 8} y={sy(t) + 4} textAnchor="end">
              {yFormat(t)}
            </text>
          ))}
          {xTicks.map((t) => (
            <text key={t} x={sx(t)} y={H - M.bottom + 18} textAnchor="middle">
              {xFormat(t)}
            </text>
          ))}
          <line x1={M.left} x2={W - M.right} y1={H - M.bottom} y2={H - M.bottom} stroke="var(--color-border-strong)" />
        </g>
        <text className="axis-title" x={(M.left + W - M.right) / 2} y={H - 6} textAnchor="middle">
          {xLabel}
        </text>
        <text className="axis-title" transform={`translate(14 ${(M.top + H - M.bottom) / 2}) rotate(-90)`} textAnchor="middle">
          {yLabel}
        </text>
        {hoverX !== null && <line x1={sx(hoverX)} x2={sx(hoverX)} y1={M.top} y2={H - M.bottom} stroke="var(--color-chart-gray)" strokeDasharray="3 3" />}
        {series.map((s) => (
          <g key={s.id}>
            <path
              d={s.points.map((p, i) => `${i ? 'L' : 'M'}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join('')}
              fill="none"
              stroke={s.color}
              strokeWidth={2}
              strokeDasharray={s.dashed ? '6 4' : undefined}
              strokeLinejoin="round"
            />
            {s.mark &&
              (() => {
                const p = s.points.find((q) => q.x === s.mark!.x);
                return p ? <circle cx={sx(p.x)} cy={sy(p.y)} r={5} fill={s.color} stroke="var(--color-surface)" strokeWidth={2} /> : null;
              })()}
            {hoverRows
              .filter((r) => r.s.id === s.id)
              .map((r) => (
                <circle key="h" cx={sx(r.p!.x)} cy={sy(r.p!.y)} r={4} fill={s.color} stroke="var(--color-surface)" strokeWidth={2} />
              ))}
          </g>
        ))}
        {ends.map(({ s, y }) => (
          <text key={s.id} x={W - M.right + 8} y={y + 4} fontSize={12} fill="var(--color-ink)">
            {s.label.length > 22 ? `${s.label.slice(0, 21)}…` : s.label}
          </text>
        ))}
      </svg>
      {hoverX !== null && hoverRows.length > 0 && (
        <div className="ac-tooltip" style={{ left: `min(calc(${tipLeft}% + 12px), calc(100% - 13rem))`, top: '2.5rem' }} role="status">
          <strong>
            {xLabel.split(' (')[0]} {xFormat(hoverX)}
          </strong>
          <table>
            <tbody>
              {hoverRows.map(({ s, p }) => (
                <tr key={s.id}>
                  <td>
                    <span className={`ac-key ${s.dashed ? 'dashed' : ''}`} style={{ color: s.color }} aria-hidden />
                    {s.label}
                  </td>
                  <td className="num">{yFormat(p!.y)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <figcaption className="small muted">{caption}</figcaption>
      <Details summary="Table view">
        <div className="table-scroll">
          <table className="result-table">
            <thead>
              <tr>
                <th scope="col">{xLabel}</th>
                {series.map((s) => (
                  <th key={s.id} scope="col" className="num">
                    {s.label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {xs.map((x) => (
                <tr key={x}>
                  <th scope="row">{xFormat(x)}</th>
                  {series.map((s) => {
                    const p = s.points.find((q) => q.x === x);
                    return (
                      <td key={s.id} className="num">
                        {p ? yFormat(p.y) : '–'}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Details>
    </figure>
  );
}

/** 2x2 confusion matrix for vessel / no vessel, shaded by row share (one hue, light to dark). */
export function ConfusionMatrix({ c, title }: { c: { tn: number; fp: number; fn: number; tp: number }; title: string }) {
  const rows = [
    { name: 'No vessel', cells: [c.tn, c.fp] },
    { name: 'Vessel', cells: [c.fn, c.tp] },
  ];
  return (
    <table className="ac-confusion">
      <caption className="small" style={{ textAlign: 'left', fontWeight: 600, paddingBottom: 'var(--space-1)' }}>
        {title}
      </caption>
      <thead>
        <tr>
          <th scope="col">Actual ↓ / Predicted →</th>
          <th scope="col">No vessel</th>
          <th scope="col">Vessel</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r, i) => {
          const total = r.cells[0] + r.cells[1];
          return (
            <tr key={r.name}>
              <th scope="row">{r.name}</th>
              {r.cells.map((v, j) => {
                const share = total ? v / total : 0;
                const correct = i === j;
                return (
                  <td
                    key={j}
                    style={{
                      background: `color-mix(in srgb, #257de0 ${Math.round(share * 85)}%, var(--color-surface))`,
                      color: share > 0.55 ? '#fff' : 'var(--color-ink)',
                      fontWeight: correct ? 600 : 400,
                    }}
                  >
                    {formatInt(v)}
                    <br />
                    <span style={{ fontSize: '0.8rem' }}>
                      {(share * 100).toFixed(1)}% {correct ? '✓' : '✗'}
                    </span>
                  </td>
                );
              })}
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

/** Horizontal bars for shares (0..1), value labeled in text. */
export function ShareBars({ rows, color, valueFormat = (v) => `${(v * 100).toFixed(1)}%` }: { rows: { label: string; value: number; note?: string }[]; color: string; valueFormat?: (v: number) => string }) {
  return (
    <div className="ac-hbar" role="list">
      {rows.map((r) => (
        <div key={r.label} role="listitem" style={{ display: 'contents' }}>
          <span>
            {r.label}
            {r.note && <span className="muted"> · {r.note}</span>}
          </span>
          <div className="ac-hbar-track" aria-hidden>
            <div className="ac-hbar-fill" style={{ width: `${Math.max(0, Math.min(1, r.value)) * 100}%`, background: color }} />
          </div>
          <span style={{ textAlign: 'right', fontVariantNumeric: 'tabular-nums' }}>{valueFormat(r.value)}</span>
        </div>
      ))}
    </div>
  );
}
