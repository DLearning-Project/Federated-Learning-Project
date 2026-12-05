import type { ReactNode } from 'react';
import { useModuleState } from '../../../app/AppStateContext';
import { Details } from '../../../components/Details';
import { formatInt } from '../../../components/format';
import type { Experiment, ExperimentsResult } from '../types';
import { ConfusionMatrix, LineChart, type LineSeries } from './charts';
import { colorOf, mib, pct, shortLabel, STATION_COLOR } from './experiments';
import { Callout, Notice, Provenance, Term } from './Learning';

export type CurveMetric = 'val_roc_auc' | 'val_loss' | 'train_loss' | 'val_ba' | 'bytes';

const METRICS: { id: CurveMetric; label: string; axis: string; fmt: (v: number) => string; explain: ReactNode }[] = [
  {
    id: 'val_roc_auc',
    label: 'Validation ROC-AUC',
    axis: 'ROC-AUC (validation)',
    fmt: (v) => v.toFixed(3),
    explain: 'How well the scores separate vessel from background windows, at any threshold. 1.0 is perfect, 0.5 is chance. Used to pick the best checkpoint.',
  },
  { id: 'val_loss', label: 'Validation loss', axis: 'Loss (validation)', fmt: (v) => v.toFixed(3), explain: 'Class-weighted cross-entropy on validation. Lower is better.' },
  {
    id: 'train_loss',
    label: 'Training loss',
    axis: 'Loss (training)',
    fmt: (v) => v.toFixed(3),
    explain: 'Average loss while training (for FedAvg: the stations’ local losses, weighted like the aggregation). Smoothed labels keep it above zero.',
  },
  { id: 'val_ba', label: 'Validation balanced accuracy', axis: 'Balanced accuracy at 0.5 (validation)', fmt: (v) => pct(v, 0), explain: 'Average of the recall on vessel and on background windows, at a fixed 0.5 threshold.' },
  { id: 'bytes', label: 'Data sent', axis: 'Data sent (MiB, cumulative)', fmt: (v) => `${v.toFixed(0)}`, explain: 'Model parameters sent between server and stations, both directions. Centralized training sends audio once instead, so it has no line here.' },
];

function valueOf(p: Experiment['curve'][number], m: CurveMetric): number | null {
  if (m === 'val_roc_auc') return p.val_roc_auc;
  if (m === 'val_loss') return p.val_loss;
  if (m === 'train_loss') return p.train_loss;
  if (m === 'val_ba') return p.val_balanced_accuracy_at_0_5;
  return p.bytes_cumulative === undefined ? null : p.bytes_cumulative / 2 ** 20;
}

export function curveSeries(exps: Experiment[], metric: CurveMetric): LineSeries[] {
  return exps
    .map((e) => ({
      id: e.id,
      label: shortLabel(e),
      color: colorOf(e),
      dashed: (e.local_epochs ?? 1) > 1,
      points: e.curve.map((p) => ({ x: p.passes, y: valueOf(p, metric) })).filter((p): p is { x: number; y: number } => p.y !== null),
      mark: metric === 'val_roc_auc' ? { x: e.selected.passes, label: 'selected' } : undefined,
    }))
    .filter((s) => s.points.length > 0);
}

export function CurvesChart({ exps, metricKey }: { exps: Experiment[]; metricKey: string }) {
  const [metric, setMetric] = useModuleState<CurveMetric>(metricKey, 'val_roc_auc');
  const m = METRICS.find((x) => x.id === metric)!;
  const series = curveSeries(exps, metric);
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-3)' }}>
      <div className="segmented" role="group" aria-label="Metric" style={{ flexWrap: 'wrap' }}>
        {METRICS.map((x) => (
          <button key={x.id} type="button" aria-pressed={metric === x.id} onClick={() => setMetric(x.id)}>
            {x.label}
          </button>
        ))}
      </div>
      <p className="small muted">{m.explain}</p>
      {series.length ? (
        <LineChart
          series={series}
          xLabel="Passes over the training data"
          yLabel={m.axis}
          yFormat={m.fmt}
          caption={`${m.label} by passes over the training data. One pass = one centralized epoch = one FedAvg round with 1 local epoch (a 3-local-epoch round is 3 passes). Dots mark the checkpoint selected on validation; dashed lines are 3 local epochs per round.`}
        />
      ) : (
        <p className="small">No data for this metric with the selected experiments.</p>
      )}
    </div>
  );
}

const ROWS: { label: ReactNode; get: (e: Experiment) => string; title?: string }[] = [
  { label: 'Test ROC-AUC', get: (e) => (e.test ? e.test.roc_auc.toFixed(3) : 'not evaluated') },
  { label: 'Test balanced accuracy', get: (e) => pct(e.test?.balanced_accuracy) },
  { label: 'Test accuracy', get: (e) => pct(e.test?.accuracy) },
  { label: 'Test F1 (vessel)', get: (e) => (e.test ? e.test.f1_vessel.toFixed(3) : '–') },
  { label: 'Test macro F1', get: (e) => (e.test ? e.test.macro_f1.toFixed(3) : '–') },
  { label: 'Test recall: vessel windows found', get: (e) => pct(e.test?.recall_vessel) },
  { label: 'Test recall: background correctly quiet', get: (e) => pct(e.test?.recall_no_vessel) },
  { label: 'Validation ROC-AUC (selected)', get: (e) => e.selected.val_roc_auc.toFixed(3) },
  { label: 'Selected after', get: (e) => `${e.selected.step} ${e.step_unit}${e.selected.step === 1 ? '' : 's'} (${e.selected.passes} passes)` },
  { label: 'Trained for', get: (e) => `${e.training.steps} ${e.step_unit}s (${e.training.passes_over_training_data} passes)` },
  { label: 'Stations', get: (e) => String(e.clients) },
  { label: 'Data sent', get: (e) => (e.federated ? mib(e.federated.bytes_total) : 'no rounds (all audio in one place)') },
  { label: 'Median time per epoch / round', get: (e) => `${e.training.median_seconds_per_step.toFixed(0)} s` },
];

export function ResultsTable({ exps }: { exps: Experiment[] }) {
  return (
    <div className="table-scroll">
      <table className="result-table">
        <caption className="small" style={{ textAlign: 'left', fontWeight: 600 }}>
          Final performance (test: evaluated once per run, after selection on validation)
        </caption>
        <thead>
          <tr>
            <th scope="col">Metric</th>
            {exps.map((e) => (
              <th key={e.id} scope="col" className="num">
                <span className={`ac-key ${(e.local_epochs ?? 1) > 1 ? 'dashed' : ''}`} style={{ color: colorOf(e) }} aria-hidden />
                {shortLabel(e)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {ROWS.map((r, i) => (
            <tr key={i}>
              <th scope="row">{r.label}</th>
              {exps.map((e) => (
                <td key={e.id} className="num">
                  {r.get(e)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function RecallTable({ exps, kind }: { exps: Experiment[]; kind: 'distance' | 'source' }) {
  const withTest = exps.filter((e) => e.test_breakdown);
  if (!withTest.length) return <p className="small muted">Per-group results appear once a run has its test evaluation.</p>;
  const key = kind === 'distance' ? 'vessel_recall_by_distance' : 'vessel_recall_by_source';
  const groups = [...new Set(withTest.flatMap((e) => e.test_breakdown![key].map((r) => r.group)))];
  if (kind === 'distance') groups.sort((a, b) => ['near', 'medium', 'far', 'unknown'].indexOf(a) - ['near', 'medium', 'far', 'unknown'].indexOf(b));
  return (
    <div className="table-scroll">
      <table className="result-table">
        <caption className="small" style={{ textAlign: 'left', fontWeight: 600 }}>
          {kind === 'distance' ? 'Test: share of vessel windows detected, by how close the nearest vessel was' : 'Test: share of vessel windows detected, by sound source heard'}
        </caption>
        <thead>
          <tr>
            <th scope="col">{kind === 'distance' ? 'Closest vessel' : 'Source'}</th>
            {withTest.map((e) => (
              <th key={e.id} scope="col" className="num">
                {shortLabel(e)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {groups.map((g) => (
            <tr key={g}>
              <th scope="row">
                {g}
                <span className="muted"> · {formatInt(withTest[0].test_breakdown![key].find((r) => r.group === g)?.windows ?? 0)} windows</span>
              </th>
              {withTest.map((e) => {
                const r = e.test_breakdown![key].find((x) => x.group === g);
                return (
                  <td key={e.id} className="num">
                    {r ? pct(r.recall) : '–'}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function StationCurves({ e }: { e: Experiment }) {
  const pts = e.curve.filter((p) => p.client_val_roc_auc);
  if (!pts.length) return null;
  const series: LineSeries[] = [
    ...['A', 'B', 'C'].map((s, k) => ({
      id: `st${k}`,
      label: `Station ${s} model`,
      color: STATION_COLOR[k],
      dashed: true,
      points: pts.map((p) => ({ x: p.step, y: p.client_val_roc_auc![k] })),
    })),
    { id: 'g', label: 'Global (after FedAvg)', color: colorOf(e), points: pts.map((p) => ({ x: p.step, y: p.val_roc_auc })) },
  ];
  return (
    <LineChart
      series={series}
      xLabel="Round"
      yLabel="ROC-AUC (validation)"
      caption={`${shortLabel(e)}: each station's own model after local training (before averaging) and the averaged global model, all scored on the same validation data.`}
    />
  );
}

function observations(exps: Experiment[]): ReactNode[] {
  const out: ReactNode[] = [];
  const tested = exps.filter((e) => e.test);
  if (tested.length >= 2) {
    const best = [...tested].sort((a, b) => b.test!.roc_auc - a.test!.roc_auc);
    const gap = best[0].test!.roc_auc - best[best.length - 1].test!.roc_auc;
    out.push(
      <>
        Highest test ROC-AUC: <strong>{shortLabel(best[0])}</strong> ({best[0].test!.roc_auc.toFixed(3)}); lowest: {shortLabel(best[best.length - 1])} ({best[best.length - 1].test!.roc_auc.toFixed(3)}). The spread is{' '}
        <strong>{gap.toFixed(3)}</strong>
        {gap < 0.02 ? '. That is small: each configuration was trained once, so another random seed could reorder them.' : '.'}
      </>,
    );
  }
  const c = exps.find((e) => e.method === 'centralized');
  const iid = exps.find((e) => e.partition === 'iid' && e.local_epochs === 1);
  const day = exps.find((e) => e.partition === 'day' && e.local_epochs === 1);
  if (c && iid)
    out.push(
      <>
        On validation, centralized peaked at {c.selected.val_roc_auc.toFixed(3)} after {c.selected.passes} passes and FedAvg IID at {iid.selected.val_roc_auc.toFixed(3)} after {iid.selected.passes}: with similar data at
        every station, averaging 3 local models came {Math.abs(c.selected.val_roc_auc - iid.selected.val_roc_auc) < 0.005 ? 'very close to' : iid.selected.val_roc_auc > c.selected.val_roc_auc ? 'out above' : 'out below'} training on everything at once.
      </>,
    );
  if (iid && day) {
    const spread = (e: Experiment) => {
      const s = e.curve.filter((p) => p.client_val_roc_auc && p.stage === 'all').map((p) => Math.max(...p.client_val_roc_auc!) - Math.min(...p.client_val_roc_auc!));
      return s.length ? s.reduce((a, b) => a + b, 0) / s.length : 0;
    };
    out.push(
      <>
        Before averaging, the three station models disagree by {spread(iid).toFixed(3)} ROC-AUC on average with IID data and by {spread(day).toFixed(3)} with by-day data. A wider gap means the stations learned more
        different things from what they heard.
      </>,
    );
  }
  const e3 = exps.find((e) => e.local_epochs === 3 && e.federated);
  const e1 = e3 && exps.find((e) => e.partition === e3.partition && e.local_epochs === 1);
  if (e3 && e1 && e3.federated && e1.federated)
    out.push(
      <>
        With 3 local epochs per round, {shortLabel(e3)} sent {mib(e3.federated.bytes_total)} instead of {mib(e1.federated.bytes_total)} for the same number of passes: fewer rounds, less communication. Compare its
        final score to see what that cost.
      </>,
    );
  return out;
}

export function ExperimentComparison({ data }: { data: ExperimentsResult }) {
  const all = data.experiments;
  const defaults = all.filter((e) => e.local_epochs === null || e.local_epochs === 1).map((e) => e.id);
  const [shown, setShown] = useModuleState<string[]>('ac.i4.shown', defaults);
  const exps = all.filter((e) => shown.includes(e.id));
  const fl = all.filter((e) => e.federated);
  const [stationRun, setStationRun] = useModuleState<string>('ac.i4.station', fl.find((e) => e.partition === 'day')?.id ?? fl[0]?.id ?? '');
  const st = all.find((e) => e.id === stationRun);
  const missing = ['fedavg_iid_e1', 'fedavg_day_e1', 'fedavg_iid_e3', 'fedavg_day_e3'].filter((id) => !all.some((e) => e.id === id));
  const obs = observations(exps);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-5)' }}>
      <p className="small">
        Every run used the same pretrained PANN MobileNetV2, the same settings (learning rate 3e-5, batch 16, label smoothing 0.1), the same validation set for choosing
        the best checkpoint, and the same test set, evaluated once at the end. One centralized <Term def="One pass over all training data.">epoch</Term> and one FedAvg{' '}
        <Term def="Server sends the model, stations train locally, server averages.">round</Term> with 1 local epoch both pass over the training data once, so curves are
        drawn against <strong>passes</strong> to compare equal amounts of training.
      </p>
      <fieldset style={{ border: 0, padding: 0, margin: 0 }}>
        <legend className="field-label">Show experiments</legend>
        <div className="ac-toggle-list">
          {all.map((e) => (
            <label key={e.id}>
              <input type="checkbox" checked={shown.includes(e.id)} onChange={() => setShown((s) => (s.includes(e.id) ? s.filter((x) => x !== e.id) : [...s, e.id]))} />
              <span className={`ac-key ${(e.local_epochs ?? 1) > 1 ? 'dashed' : ''}`} style={{ color: colorOf(e) }} aria-hidden />
              {shortLabel(e)}
            </label>
          ))}
        </div>
        {missing.length > 0 && <p className="small muted">Still training or not yet exported: {missing.join(', ')}.</p>}
      </fieldset>

      {exps.length === 0 ? (
        <p>Select at least one experiment.</p>
      ) : (
        <>
          <CurvesChart exps={exps} metricKey="ac.i4.metric" />
          <ResultsTable exps={exps} />
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 'var(--space-5)' }}>
            {exps.map((e) => (
              <ConfusionMatrix key={e.id} c={(e.test ?? e.val).confusion} title={`${shortLabel(e)} · ${e.test ? 'test' : 'validation'}`} />
            ))}
          </div>
          <div className="grid-2" style={{ alignItems: 'start' }}>
            <RecallTable exps={exps} kind="distance" />
            <RecallTable exps={exps} kind="source" />
          </div>
          <p className="small muted">
            The model answers one question (is any vessel present?), so “per class” means vessel versus background. The tables above split the vessel windows by distance and by which sources were heard.
          </p>
        </>
      )}

      {st && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-3)' }}>
          <h4>Inside a FedAvg run: station models before averaging</h4>
          <div className="segmented" role="group" aria-label="FedAvg run" style={{ flexWrap: 'wrap' }}>
            {fl.map((e) => (
              <button key={e.id} type="button" aria-pressed={stationRun === e.id} onClick={() => setStationRun(e.id)}>
                {shortLabel(e)}
              </button>
            ))}
          </div>
          <StationCurves e={st} />
        </div>
      )}

      <Provenance source="Measured training run" computation="Precomputed" note={`exported ${new Date(data.generated_at).toLocaleString()}`} />
      {obs.length > 0 && (
        <Notice>
          <ul style={{ margin: 0, paddingLeft: '1.2rem' }}>
            {obs.map((o, i) => (
              <li key={i}>{o}</li>
            ))}
          </ul>
        </Notice>
      )}
      <Callout title="Guided questions">
        <ul style={{ margin: 0, paddingLeft: '1.2rem' }}>
          <li>Which strategy got the highest measured test score? Is the gap bigger than the run-to-run noise you would expect?</li>
          <li>Which reached its best validation score in the fewest passes?</li>
          <li>Does the best overall configuration also detect far vessels best?</li>
          <li>How might the by-day station data explain what you see?</li>
          <li>What limits how strongly we can conclude anything here?</li>
        </ul>
      </Callout>
      <Details summary="Experiment details and limitations">
        <ul className="small">
          {data.limitations.map((l) => (
            <li key={l}>{l}</li>
          ))}
          <li>{data.selection_rule}.</li>
        </ul>
        <div className="table-scroll">
          <table className="result-table">
            <thead>
              <tr>
                <th scope="col">Experiment</th>
                <th scope="col">Run</th>
                <th scope="col">Stations / weights</th>
                <th scope="col">Rounds</th>
              </tr>
            </thead>
            <tbody>
              {all.map((e) => (
                <tr key={e.id}>
                  <th scope="row">{shortLabel(e)}</th>
                  <td className="mono small">{e.run_id}</td>
                  <td>{e.federated ? e.federated.client_sample_counts.map((n, i) => `${formatInt(n)} (${pct(e.federated!.aggregation_weights[i], 0)})`).join(', ') : '1 (all data)'}</td>
                  <td>{e.federated ? `${e.federated.head_rounds} head + ${e.federated.rounds_all_layers} all-layer, ${e.federated.local_epochs} local epoch(s)` : `${e.training.steps} epochs (early stopping)`}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Details>
    </div>
  );
}
