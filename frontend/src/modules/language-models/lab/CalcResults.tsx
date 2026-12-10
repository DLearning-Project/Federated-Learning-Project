import type { ReactNode } from 'react';

import { formatBytes, formatInt, formatNumber, formatPercent } from '../../../components/format';
import type { Level, LoraCalcResponse } from '../types';
import { M, MathAssumptions } from './Math';

/** Ids the Developer View uses to highlight a figure (see resultLabel in CalculatorDevView). */
export type MetricId = 'trainable' | 'trainable-bar' | 'upload';

interface Metric {
  id?: MetricId;
  label: ReactNode;
  value: string;
  eq?: ReactNode;
  note?: ReactNode;
}

const SAME_RANK = 'This estimate assumes the server returns an adapter of the same rank.';
const SAME_SIZE = /same adapter size/i;

const ratioText = (x: number) => `${formatNumber(x, x < 1 ? 2 : 1)}×`;

/** Trainable parameters for one weight matrix: both bars share one scale. */
function ParameterBars({ full, adapter }: { full: number; adapter: number }) {
  const scale = Math.max(full, adapter);
  const rows = [
    { id: undefined, label: 'Full fine-tuning of W', value: full, color: 'var(--color-yellow)' },
    { id: 'trainable-bar' as const, label: 'LoRA adapters (A + B)', value: adapter, color: 'var(--color-orange)' },
  ];
  return (
    <section className="lm-calc-bars" aria-labelledby="lm-calc-bars-title">
      <div className="lm-calc-bars-head">
        <h3 id="lm-calc-bars-title">Trainable parameters for one weight matrix</h3>
        <p className="small muted">Percentages compare each bar with full fine-tuning, the 100% baseline.</p>
      </div>
      {rows.map((row) => {
        const pct = row.value / full;
        return (
          <div className="meter" key={row.label} data-metric={row.id}>
            <div className="meter-head">
              <strong>{row.label}</strong>
              <span>
                {formatInt(row.value)} parameters ({formatPercent(pct, pct < 0.01 ? 2 : 1)})
              </span>
            </div>
            <div className="meter-track" aria-hidden>
              <span className="meter-fill" style={{ width: `max(3px, ${(row.value / scale) * 100}%)`, background: row.color }} />
            </div>
          </div>
        );
      })}
    </section>
  );
}

function MetricGrid({ metrics, label }: { metrics: Metric[]; label: string }) {
  return (
    <div className="lm-metrics" role="list" aria-label={label}>
      {metrics.map((m, i) => (
        <div key={i} className="lm-metric" role="listitem" data-metric={m.id}>
          <span className="lm-metric-label">{m.label}</span>
          <span className="lm-metric-value">{m.value}</span>
          <span className="lm-metric-eq">{m.eq}</span>
          <span className="lm-metric-note">{m.note}</span>
        </div>
      ))}
    </div>
  );
}

/** Results card body for "Explore communication costs". Numbers come from the calculator API. */
export function CalcResults({ data, level }: { data: LoraCalcResponse; level: Level }) {
  const { inputs: inp, results: r } = data;
  const ratio: Metric = { label: 'Full fine-tuning ÷ LoRA', value: ratioText(r.savings_ratio), note: 'Trainable parameter ratio' };
  const upload: Metric = { id: 'upload', label: 'Upload per client per round', value: formatBytes(r.per_client_update_bytes), note: `Full fine-tuning upload: ${formatBytes(r.full_update_bytes)}` };
  // Same-size upload/download is the key assumption behind the totals; list it first.
  const assumptions = [...data.assumptions].sort((a, b) => Number(SAME_SIZE.test(b)) - Number(SAME_SIZE.test(a)));

  let body: ReactNode;
  if (level === 'beginner') {
    body = (
      <MetricGrid
        label="Communication results"
        metrics={[
          upload,
          ratio,
          { label: 'Total data exchanged', value: formatBytes(r.total_bytes), note: 'Uploads and downloads across all clients and rounds.' },
        ]}
      />
    );
  } else {
    const adv = level === 'researcher';
    const lora = String.raw`r\,(d_{\text{in}} + d_{\text{out}})`;
    const perMatrix: Metric[] = [
      {
        id: 'trainable',
        label: 'Trainable adapter parameters',
        value: formatInt(r.adapter_params),
        eq: adv && <M tex={lora} />,
        note: adv ? (
          <>
            <M tex={String.raw`A = r\,d_{\text{in}}`} />: {formatInt(r.a_params)} · <M tex={String.raw`B = d_{\text{out}}\,r`} />: {formatInt(r.b_params)}
          </>
        ) : (
          `A: ${formatInt(r.a_params)} · B: ${formatInt(r.b_params)}`
        ),
      },
      { ...ratio, eq: adv && <M tex={String.raw`\dfrac{d_{\text{in}}\,d_{\text{out}}}{${lora}}`} /> },
      { ...upload, eq: adv && <M tex={String.raw`${lora}\,b`} /> },
    ];
    const totals: Metric[] = [
      { label: 'Total upload', value: formatBytes(r.total_upload_bytes), eq: adv && <M tex={String.raw`K\,T\,${lora}\,b`} /> },
      { label: 'Total download', value: formatBytes(r.total_download_bytes), eq: adv && <M tex={String.raw`K\,T\,${lora}\,b`} />, note: SAME_RANK },
      { label: 'Total data exchanged', value: formatBytes(r.total_bytes), eq: adv && <M tex={String.raw`2\,K\,T\,${lora}\,b`} />, note: 'Total upload + total download' },
    ];
    body = (
      <>
        <MetricGrid label="One weight matrix" metrics={perMatrix} />
        <p className="small lm-calc-totals-note">
          Totals cover all {formatInt(inp.clients)} participating clients over {formatInt(inp.rounds)} communication rounds.
          {adv && (
            <>
              {' '}
              <M tex="K" /> = participating clients ({formatInt(inp.clients)}), <M tex="T" /> = communication rounds ({formatInt(inp.rounds)}), <M tex="b" /> = bytes
              per parameter ({inp.bytes_per_param}).
            </>
          )}
        </p>
        <MetricGrid label="Totals" metrics={totals} />
      </>
    );
  }

  return (
    <div className="lm-calc-results-body">
      <ParameterBars full={r.full_params} adapter={r.adapter_params} />
      {body}
      <p className="small muted">Bytes use decimal units: 1 MB = 1,000,000 bytes. Totals are added from exact byte counts before rounding.</p>
      <MathAssumptions assumptions={assumptions} />
    </div>
  );
}
