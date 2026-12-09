import type { SimResult } from '../engine/simulate';
import { totalClients } from '../engine/simulate';
import type { TwinConfig } from '../engine/simulate';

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
  const summary = `${title}: ${values.map((v, i) => `round ${i + 1} ${v.toFixed(digits)}${unit}`).join(', ')}${limit !== undefined ? `. ${limitLabel} ${limit}${unit}` : ''}`;
  return (
    <figure className="dt-chart">
      <figcaption>
        <strong>{title}</strong> <span className="small muted">({unit.trim() || 'share'})</span>
      </figcaption>
      <svg viewBox={`0 0 ${w} ${h}`} role="img" aria-label={summary} className="dt-svg">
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
