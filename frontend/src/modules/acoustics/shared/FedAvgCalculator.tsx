import { formatInt, formatNumber, formatPercent } from '../../../components/format';
import { useModuleState } from '../../../app/AppStateContext';
import { parseNumber } from '../../../components/NumberField';
import { AssumptionsList } from '../../../components/Results';
import { ApiErrorState, EmptyState, LoadingState, StatusMessage } from '../../../components/StatusMessage';
import { useApiAction } from '../../../hooks/useApiAction';
import { aggregateFedAvg } from '../api';
import { StackedBars } from '../Charts';
import distributions from '../data/label_distributions.json';
import type { ClientRow, ExperimentsResult, FedAvgInput, FedAvgResponse, Scenario } from '../types';
import { STATION_COLOR } from './experiments';
import { Provenance } from './Learning';

/**
 * FedAvg calculator (Intermediate, card I3). Sample counts and tiny toy vectors are
 * sent to POST /acoustics/aggregate; the result is a live computation on illustrative
 * vectors. "Use real counts" loads the measured station sizes of the training runs.
 */

export const CALC_KEY = 'ac.calc';
const MAX_SAMPLES = 6000;

export function rowsFor(scenario: Scenario): ClientRow[] {
  const counts = distributions.scenarios[scenario].counts;
  return distributions.clients.map((name, i) => ({
    name,
    samples: String(counts[i].reduce((a, b) => a + b, 0)),
    vector: distributions.toy_vectors[i].map(String),
  }));
}

function parseRows(rows: ClientRow[]): { input: FedAvgInput | null; errors: string[] } {
  const errors: string[] = [];
  const clients = rows.map((r) => {
    const [n, nErr] = parseNumber(r.samples, { min: 0, max: 10_000_000, integer: true, label: `${r.name} samples` });
    if (nErr) errors.push(nErr);
    const vector = r.vector.map((v, j) => {
      const [x, xErr] = parseNumber(v, { min: -1e6, max: 1e6, label: `${r.name} parameter ${j + 1}` });
      if (xErr) errors.push(xErr);
      return x;
    });
    return { name: r.name, sample_count: n, vector };
  });
  if (!errors.length && clients.every((c) => c.sample_count === 0)) errors.push('At least one station needs more than zero samples.');
  return { input: errors.length ? null : { clients }, errors };
}

/** θ1 vs θ2 of each station, the FedAvg global vector and the plain mean. */
function VectorPlot({ data }: { data: FedAvgResponse }) {
  const pts = data.inputs.clients.map((c) => c.vector);
  const g = data.results.global_vector;
  const m = data.results.unweighted_mean;
  const all = [...pts, g, m];
  const lo = Math.min(0, ...all.flatMap((v) => [v[0], v[1] ?? 0]));
  const hi = Math.max(1, ...all.flatMap((v) => [v[0], v[1] ?? 0]));
  const S = 260;
  const P = 34;
  const sc = (v: number) => P + ((v - lo) / (hi - lo || 1)) * (S - 2 * P);
  const X = (v: number[]) => sc(v[0]);
  const Y = (v: number[]) => S - sc(v[1] ?? 0);
  return (
    <figure style={{ margin: 0, maxWidth: '22rem' }}>
      <svg viewBox={`0 0 ${S} ${S}`} role="img" aria-label="Each station's parameters θ1 and θ2, the FedAvg global vector and the plain mean" style={{ width: '100%', height: 'auto', background: 'var(--color-subtle)', borderRadius: 'var(--radius-sm)' }}>
        <line x1={P} y1={S - P} x2={S - P / 2} y2={S - P} stroke="var(--color-border-strong)" />
        <line x1={P} y1={S - P} x2={P} y2={P / 2} stroke="var(--color-border-strong)" />
        <text x={S - P / 2} y={S - P + 16} fontSize={11} textAnchor="end" fill="var(--color-muted)">
          θ1
        </text>
        <text x={P - 8} y={P / 2 + 8} fontSize={11} textAnchor="end" fill="var(--color-muted)">
          θ2
        </text>
        {pts.map((v, i) => (
          <g key={i}>
            <line x1={X(v)} y1={Y(v)} x2={X(g)} y2={Y(g)} stroke={STATION_COLOR[i % 3]} strokeWidth={1.5} strokeDasharray="3 3" />
            <circle cx={X(v)} cy={Y(v)} r={7} fill={STATION_COLOR[i % 3]} stroke="var(--color-surface)" strokeWidth={2} />
            <text x={X(v) + 10} y={Y(v) - 8} fontSize={11} fill="var(--color-ink)">
              {data.inputs.clients[i].name}
            </text>
          </g>
        ))}
        <rect x={X(m) - 5} y={Y(m) - 5} width={10} height={10} fill="none" stroke="var(--color-chart-gray)" strokeWidth={2} />
        <text x={X(m) - 9} y={Y(m) + 4} fontSize={11} textAnchor="end" fill="var(--color-muted)">
          plain mean
        </text>
        <path d={`M${X(g)},${Y(g) - 8} L${X(g) + 8},${Y(g)} L${X(g)},${Y(g) + 8} L${X(g) - 8},${Y(g)} Z`} fill="var(--color-ink)" stroke="var(--color-surface)" strokeWidth={2} />
        <text x={X(g) + 11} y={Y(g) + 4} fontSize={11} fontWeight={600} fill="var(--color-ink)">
          FedAvg global
        </text>
      </svg>
      <figcaption className="small muted">Dashed lines: each station's pull on the global model. The diamond sits closer to stations with more samples.</figcaption>
    </figure>
  );
}

export function FedAvgCalculator({ experiments }: { experiments?: ExperimentsResult }) {
  const [scenario, setScenario] = useModuleState<Scenario>('ac.scenario', 'balanced');
  const [rows, setRows] = useModuleState<ClientRow[]>('ac.rows', rowsFor('balanced'));
  const [showErrors, setShowErrors] = useModuleState('ac.showErrors', false);
  const { state, data, run, reset } = useApiAction(CALC_KEY, aggregateFedAvg);

  const { input, errors } = parseRows(rows);
  const stale = data && input && JSON.stringify(data.inputs.clients) !== JSON.stringify(input.clients);
  const setSamples = (i: number, v: string) => setRows((rs) => rs.map((r, k) => (k === i ? { ...r, samples: v } : r)));
  const setParam = (i: number, j: number, v: string) => setRows((rs) => rs.map((r, k) => (k === i ? { ...r, vector: r.vector.map((x, q) => (q === j ? v : x)) } : r)));

  const submit = () => {
    setShowErrors(true);
    if (input) void run(input);
  };
  const loadCounts = (counts: number[]) => setRows((rs) => rs.map((r, i) => ({ ...r, samples: String(counts[i] ?? 0) })));

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-4)' }}>
      <div className="field">
        <span className="field-label">What each station hears (illustrative label mix)</span>
        <div className="segmented" role="group" aria-label="Label distribution">
          {(['balanced', 'skewed'] as Scenario[]).map((s) => (
            <button key={s} type="button" aria-pressed={scenario === s} onClick={() => setScenario(s)}>
              {s === 'balanced' ? 'Balanced labels' : 'Skewed labels'}
            </button>
          ))}
        </div>
      </div>
      <StackedBars clients={distributions.clients} classes={distributions.classes} counts={distributions.scenarios[scenario].counts} />
      <Provenance source="Illustrative example" computation="Static" note="toy vessel classes, not from QiandaoEar22" />

      <div className="btn-row" style={{ flexWrap: 'wrap' }}>
        <button type="button" className="btn btn-secondary" onClick={() => loadCounts(rowsFor(scenario).map((r) => Number(r.samples)))}>
          Use these illustrative counts
        </button>
        {experiments && (
          <>
            <button type="button" className="btn btn-secondary" onClick={() => loadCounts(experiments.partitions.iid.map((c) => c.windows))}>
              Use real IID station sizes
            </button>
            <button type="button" className="btn btn-secondary" onClick={() => loadCounts(experiments.partitions.day.map((c) => c.windows))}>
              Use real by-day station sizes
            </button>
          </>
        )}
      </div>

      <div className="workbench">
        <form
          className="form"
          noValidate
          onSubmit={(e) => {
            e.preventDefault();
            submit();
          }}
        >
          {rows.map((r, i) => {
            const n = Number(r.samples) || 0;
            return (
              <fieldset key={r.name} className="field" style={{ border: '1px solid var(--color-border)', borderRadius: 'var(--radius-md)', padding: 'var(--space-3) var(--space-4)', margin: 0 }}>
                <legend style={{ fontWeight: 600, padding: '0 var(--space-1)' }}>
                  <span className="swatch" style={{ display: 'inline-block', width: 10, height: 10, borderRadius: 999, background: STATION_COLOR[i], marginRight: 6 }} aria-hidden />
                  {r.name}
                </legend>
                <label className="field-label" htmlFor={`ac-n-${i}`}>
                  <span>Samples n{i + 1}</span>
                </label>
                <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1fr) 6.5rem', gap: 'var(--space-2)', alignItems: 'center' }}>
                  <input type="range" min={0} max={Math.max(MAX_SAMPLES, n)} step={10} value={n} aria-label={`${r.name} samples slider`} onChange={(e) => setSamples(i, e.target.value)} style={{ accentColor: 'var(--color-ink)' }} />
                  <input id={`ac-n-${i}`} className="input compact" type="number" min={0} step={1} value={r.samples} onChange={(e) => setSamples(i, e.target.value)} />
                </div>
                <span className="field-label" style={{ marginTop: 'var(--space-2)' }}>
                  Toy parameters θ
                </span>
                <div style={{ display: 'grid', gridTemplateColumns: `repeat(${r.vector.length}, minmax(0, 1fr))`, gap: 'var(--space-2)' }}>
                  {r.vector.map((v, j) => (
                    <input key={j} className="input compact" type="number" step="any" aria-label={`${r.name} parameter ${j + 1}`} value={v} onChange={(e) => setParam(i, j, e.target.value)} />
                  ))}
                </div>
              </fieldset>
            );
          })}
          <p className="small">
            Total samples: <strong>{formatInt(rows.reduce((a, r) => a + (Number(r.samples) || 0), 0))}</strong>
          </p>
          {showErrors && errors.length > 0 && (
            <StatusMessage tone="error" title="Please fix these inputs">
              <ul>
                {errors.map((e) => (
                  <li key={e}>{e}</li>
                ))}
              </ul>
            </StatusMessage>
          )}
          <div className="btn-row">
            <button type="submit" className="btn btn-primary" disabled={state.status === 'loading'}>
              {state.status === 'loading' ? 'Aggregating…' : 'Aggregate'}
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => {
                setRows(rowsFor('balanced'));
                setScenario('balanced');
                setShowErrors(false);
                reset();
              }}
            >
              Reset
            </button>
          </div>
        </form>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-4)', minWidth: 0 }}>
          {state.status === 'loading' && <LoadingState label="Aggregating…" />}
          {state.status === 'error' && <ApiErrorState error={state.error} onRetry={submit} />}
          {state.status === 'idle' && !data && <EmptyState>Press Aggregate to compute each station's weight and the global vector.</EmptyState>}
          {stale && state.status !== 'loading' && <StatusMessage tone="warning">Inputs changed since the last aggregation. Press Aggregate to update.</StatusMessage>}
          {data && (
            <>
              <h4>Global aggregation weights</h4>
              {data.results.weights.map((w, i) => (
                <div className="meter" key={w.name}>
                  <div className="meter-head">
                    <strong>{w.name}</strong>
                    <span>
                      {formatInt(w.sample_count)} / {formatInt(data.results.total_samples)} = {formatPercent(w.weight)}
                    </span>
                  </div>
                  <div className="meter-track" aria-hidden>
                    <span className="meter-fill" style={{ width: `${w.weight * 100}%`, background: STATION_COLOR[i % 3] }} />
                  </div>
                </div>
              ))}
              <VectorPlot data={data} />
              <div className="table-scroll">
                <table className="result-table">
                  <caption className="visually-hidden">Station vectors, FedAvg global vector and plain mean</caption>
                  <thead>
                    <tr>
                      <th scope="col">Parameter</th>
                      {data.inputs.clients.map((c) => (
                        <th scope="col" key={c.name} className="num">
                          {c.name}
                        </th>
                      ))}
                      <th scope="col" className="num">
                        FedAvg global
                      </th>
                      <th scope="col" className="num">
                        Plain mean
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.results.global_vector.map((g, j) => (
                      <tr key={j}>
                        <th scope="row">θ{j + 1}</th>
                        {data.inputs.clients.map((c) => (
                          <td key={c.name} className="num">
                            {formatNumber(c.vector[j], 3)}
                          </td>
                        ))}
                        <td className="num">
                          <strong>{formatNumber(g, 3)}</strong>
                        </td>
                        <td className="num muted">{formatNumber(data.results.unweighted_mean[j], 3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <Provenance source="Illustrative example" computation="Live" note="toy vectors; the weights are the exact FedAvg formula" />
              <AssumptionsList assumptions={data.assumptions} />
            </>
          )}
        </div>
      </div>
    </div>
  );
}
