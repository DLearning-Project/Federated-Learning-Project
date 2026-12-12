import { HORIZON, totalClients, type SimResult, type TwinConfig } from '../engine/simulate';

function Bars({ title, unit, values, limit, limitLabel, selected, onSelect, digits = 0, max: maxOverride }: {
  title: string;
  unit: string;
  values: number[];
  limit?: number;
  limitLabel?: string;
  selected: number;
  onSelect: (round: number) => void;
  digits?: number;
  max?: number;
}) {
  const w = 300;
  const h = 130;
  const pad = { l: 8, r: 8, t: 16, b: 22 };
  const max = Math.max(maxOverride ?? 0, limit ?? 0, ...values, 1e-9) * 1.1;
  const bw = (w - pad.l - pad.r) / Math.max(1, values.length);
  const y = (v: number) => pad.t + (h - pad.t - pad.b) * (1 - v / max);
  const empty = values.every((v) => v === 0);
  const summary = `${title}: ${values.map((v, i) => `round ${i + 1} ${v.toFixed(digits)}${unit}`).join(', ')}${limit !== undefined ? `. ${limitLabel} ${limit}${unit}` : ''}`;
  return (
    <figure className="dt-chart">
      <figcaption>
        <strong>{title}</strong> <span className="small muted">({unit.trim() || 'share'})</span>
      </figcaption>
      {empty && <p className="small muted dt-chart-empty">None in this setup: no update crosses a server link.</p>}
      <svg viewBox={`0 0 ${w} ${h}`} role="img" aria-label={summary} className="dt-svg" style={empty ? { display: 'none' } : undefined}>
        {values.map((v, i) => (
          <g key={i} onClick={() => onSelect(i + 1)} style={{ cursor: 'pointer' }}>
            <rect x={pad.l + i * bw + 2} y={y(v)} width={Math.max(2, bw - 4)} height={h - pad.b - y(v)} fill={i + 1 === selected ? 'var(--color-orange)' : 'var(--color-chart-gray)'} stroke="var(--color-ink)" strokeWidth={i + 1 === selected ? 1.5 : 0} rx={2} />
            <rect x={pad.l + i * bw} y={pad.t} width={bw} height={h - pad.t - pad.b} fill="transparent" />
            <text x={pad.l + i * bw + bw / 2} y={h - 7} textAnchor="middle" fontSize={11} fill="var(--color-muted)">
              {i + 1}
            </text>
          </g>
        ))}
        {limit !== undefined && (
          <g>
            <line x1={pad.l} x2={w - pad.r} y1={y(limit)} y2={y(limit)} stroke="var(--color-ink)" strokeDasharray="5 3" />
            <text x={w - pad.r} y={y(limit) - 4} textAnchor="end" fontSize={11} fill="var(--color-ink)">
              {limitLabel}
            </text>
          </g>
        )}
      </svg>
    </figure>
  );
}

/** Time, participation, energy and server-link traffic per round. Click a bar to select that round. */
export function RoundCharts({ config, result, round, onSelect }: { config: TwinConfig; result: SimResult; round: number; onSelect: (r: number) => void }) {
  const n = totalClients(config.counts) || 1;
  return (
    <div className="dt-charts">
      <Bars title="Round time" unit=" s" values={result.rounds.map((r) => r.roundS)} limit={config.limits.deadlineS} limitLabel="deadline" selected={round} onSelect={onSelect} />
      <Bars title="Clients that contributed" unit="" values={result.rounds.map((r) => r.participants / n)} max={1} digits={2} selected={round} onSelect={onSelect} />
      <Bars title="Energy" unit=" Wh" values={result.rounds.map((r) => r.energyWh)} digits={1} selected={round} onSelect={onSelect} />
      <Bars title="Traffic into the server" unit=" MB" values={result.rounds.map((r) => r.serverMB)} selected={round} onSelect={onSelect} />
    </div>
  );
}

/** Projected accuracy over HORIZON rounds for this setup (solid) and optionally a baseline (dashed). Simulated, not measured. */
export function AccuracyCurve({ result, baseline, label = 'Your setup' }: { result: SimResult; baseline?: SimResult; label?: string }) {
  const w = 380;
  const h = 200;
  const pad = { l: 38, r: 12, t: 12, b: 28 };
  const lo = Math.floor(Math.min(result.projection.params.floor, baseline?.projection.params.floor ?? 100) / 5) * 5;
  const x = (r: number) => pad.l + ((w - pad.l - pad.r) * r) / HORIZON;
  const y = (v: number) => pad.t + (h - pad.t - pad.b) * (1 - (v - lo) / (100 - lo));
  const path = (c: number[]) => c.map((v, r) => `${r === 0 ? 'M' : 'L'}${x(r).toFixed(1)} ${y(v).toFixed(1)}`).join(' ');
  const t = result.projection.target;
  const summary = `Projected accuracy after ${HORIZON} rounds: ${result.projection.accuracyAtHorizon.toFixed(1)} percent${baseline ? `, baseline ${baseline.projection.accuracyAtHorizon.toFixed(1)} percent` : ''}. Target ${t} percent.`;
  return (
    <figure className="dt-chart">
      <svg viewBox={`0 0 ${w} ${h}`} role="img" aria-label={summary} className="dt-svg">
        {[lo, (lo + 100) / 2, 100].map((v) => (
          <g key={v}>
            <line x1={pad.l} x2={w - pad.r} y1={y(v)} y2={y(v)} stroke="var(--color-border)" />
            <text x={pad.l - 6} y={y(v) + 4} textAnchor="end" fontSize={11} fill="var(--color-muted)">
              {v}%
            </text>
          </g>
        ))}
        {[0, 25, 50, 75, 100].map((r) => (
          <text key={r} x={x(r)} y={h - 8} textAnchor="middle" fontSize={11} fill="var(--color-muted)">
            {r}
          </text>
        ))}
        <line x1={pad.l} x2={w - pad.r} y1={y(t)} y2={y(t)} stroke="var(--color-orange)" strokeWidth={1.5} strokeDasharray="2 3" />
        <text x={w - pad.r} y={y(t) - 4} textAnchor="end" fontSize={11} fill="var(--color-ink)">
          target {t}%
        </text>
        {baseline && <path d={path(baseline.projection.curve)} fill="none" stroke="var(--color-ink)" strokeWidth={2} strokeDasharray="6 4" opacity={0.6} />}
        <path d={path(result.projection.curve)} fill="none" stroke="var(--color-ink)" strokeWidth={2.5} />
      </svg>
      <figcaption className="small muted">
        Rounds (horizontal) against projected accuracy. Solid: {label}.{baseline ? ' Dashed: baseline.' : ''} Simulated from how much data takes part each round, not a real training result.
      </figcaption>
    </figure>
  );
}
