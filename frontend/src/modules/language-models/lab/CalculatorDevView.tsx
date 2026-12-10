import { useEffect, useId, useState } from 'react';

import { formatInt } from '../../../components/format';
import type { Level, LoraCalcInput, LoraCalcResponse, LoraForm } from '../types';
import { parseForm } from './calcForm';

/** Editable assignments, in the order they appear in the snippet. */
const CODE_VARS = [
  { name: 'input_dim', key: 'd_in', label: 'Input dimension' },
  { name: 'output_dim', key: 'd_out', label: 'Output dimension' },
  { name: 'rank', key: 'rank', label: 'LoRA rank' },
  {
    name: 'bytes_per_param',
    key: 'bytes_per_param',
    label: 'Bytes per parameter',
  },
] as const satisfies readonly {
  name: string;
  key: keyof LoraForm;
  label: string;
}[];

export type FormulaLine = 'trainable' | 'upload';

const FORMULAS: { id: FormulaLine; code: string }[] = [
  {
    id: 'trainable',
    code: 'trainable_params = rank * (input_dim + output_dim)',
  },
  { id: 'upload', code: 'upload_bytes = trainable_params * bytes_per_param' },
];

export function formToCode(form: LoraForm): string {
  return CODE_VARS.map((v) => `${v.name} = ${form[v.key]}`).join('\n');
}

/**
 * Reads only `name = number` lines for the four supported names. Nothing is executed:
 * values are merged into the Settings form and checked with the same parseForm.
 */
export function parseCode(code: string, form: LoraForm): { form: LoraForm; input: LoraCalcInput } | { errors: string[] } {
  const errors: string[] = [];
  const seen = new Map<string, string>();
  const flagged = new Set<string>();
  code.split('\n').forEach((raw, i) => {
    const line = raw.replace(/#.*$/, '').trim();
    if (!line) return;
    const n = i + 1;
    const m = /^([A-Za-z_]\w*)\s*=\s*(.*)$/.exec(line);
    if (!m) {
      errors.push(`Line ${n}: expected an assignment such as rank = 32.`);
      return;
    }
    const [, name, value] = m;
    if (!CODE_VARS.some((v) => v.name === name)) {
      errors.push(`Line ${n}: ${name} is not an editable input. Edit input_dim, output_dim, rank or bytes_per_param.`);
      return;
    }
    if (seen.has(name)) {
      flagged.add(name);
      errors.push(`Line ${n}: ${name} is assigned twice.`);
      return;
    }
    if (!/^[+-]?\d+(_\d+)*(\.\d+)?$/.test(value)) {
      flagged.add(name);
      errors.push(`Line ${n}: ${name} must be a plain number. Expressions are not run here.`);
      return;
    }
    seen.set(name, value.replace(/_/g, ''));
  });
  for (const v of CODE_VARS)
    if (!seen.has(v.name) && !flagged.has(v.name)) errors.push(`${v.name} is missing. Add a line such as ${v.name} = ${form[v.key] || 1}.`);
  if (errors.length) return { errors };

  const next: LoraForm = { ...form };
  for (const v of CODE_VARS) next[v.key] = seen.get(v.name)!;
  const { input, errors: formErrors } = parseForm(next);
  if (!input) {
    return {
      errors: Object.entries(formErrors).map(([key, msg]) => {
        const v = CODE_VARS.find((c) => c.key === key);
        return v ? `${v.name}: ${msg}` : `Settings: ${msg} Fix it in the Settings form, then run again.`;
      }),
    };
  }
  return { form: next, input };
}

/** Which Results figure each formula line points at, per audience level. */
export function resultLabel(line: FormulaLine, level: Level): string {
  if (line === 'upload') return 'Upload per client per round';
  return level === 'beginner' ? 'the LoRA adapters (A + B) bar' : 'Trainable adapter parameters';
}

type Run = LoraCalcResponse;

export function CalculatorDevView({
  form,
  level,
  data,
  current,
  loading,
  highlight,
  onHighlight,
  onApply,
  onOpenDesign,
  resetSignal,
}: {
  form: LoraForm;
  level: Level;
  data: LoraCalcResponse | null;
  /** True when `data` matches the current settings. */
  current: boolean;
  loading: boolean;
  highlight: FormulaLine | null;
  onHighlight: (line: FormulaLine | null) => void;
  onApply: (form: LoraForm, input: LoraCalcInput) => void;
  onOpenDesign: () => void;
  /** Incremented by the calculator's "Reset calculator": clears the draft, errors, run history and activity. */
  resetSignal: number;
}) {
  const id = useId();
  const applied = formToCode(form);
  // null = follow the settings; a string = the learner's unapplied draft.
  const [draft, setDraft] = useState<string | null>(null);
  const [errors, setErrors] = useState<string[]>([]);
  const code = draft ?? applied;
  const dirty = draft !== null && draft !== applied;

  // Keep the two most recent calculations so learners can compare a change.
  const [runs, setRuns] = useState<{ prev: Run | null; cur: Run | null }>({
    prev: null,
    cur: data,
  });
  useEffect(() => {
    setRuns((r) => (data && data !== r.cur ? { prev: r.cur, cur: data } : r));
  }, [data]);

  // "Reset calculator" starts the experiment over. The panel itself stays open or closed.
  useEffect(() => {
    if (resetSignal === 0) return;
    setDraft(null);
    setErrors([]);
    setRuns({ prev: null, cur: null });
  }, [resetSignal]);

  const runCode = () => {
    const parsed = parseCode(code, form);
    if ('errors' in parsed) {
      setErrors(parsed.errors);
      return;
    }
    setErrors([]);
    setDraft(null);
    onApply(parsed.form, parsed.input);
  };

  // "Discard edits": restore the editor from the current Settings. Results and run history stay.
  const discardEdits = () => {
    setDraft(null);
    setErrors([]);
  };

  const r = current && data ? data.results : null;
  const values: Record<FormulaLine, string> = {
    trainable: r ? formatInt(r.adapter_params) : '…',
    upload: r ? `${formatInt(r.per_client_update_bytes)} bytes` : '…',
  };

  return (
    <details className="card lm-dev">
      <summary>
        Developer View <span className="lm-dev-tag">Python-style</span>
      </summary>
      <div className="lm-dev-body">
        <p className="small muted">
          Change the input values and click Run to update Settings, Matrix shapes, and Results.
        </p>

        <div className="lm-dev-head">
          <label htmlFor={`${id}-code`} className="lm-dev-label">
            Editable inputs
          </label>
          {dirty && (
            <span className="lm-dev-dirty" role="status">
              Unapplied changes
            </span>
          )}
        </div>
        <textarea
          id={`${id}-code`}
          className="lm-dev-editor"
          value={code}
          rows={4}
          spellCheck={false}
          autoCapitalize="off"
          autoComplete="off"
          aria-describedby={`${id}-help${errors.length ? ` ${id}-err` : ''}`}
          aria-invalid={errors.length > 0}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={(e) => {
            if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
              e.preventDefault();
              runCode();
            }
          }}
        />
        <p id={`${id}-help`} className="small muted lm-dev-help">
          Edit the numbers for <code>input_dim</code>, <code>output_dim</code>, <code>rank</code> and <code>bytes_per_param</code>. Same limits as Settings.
        </p>
        {errors.length > 0 && (
          <div id={`${id}-err`} className="lm-dev-errors" role="alert">
            <strong>Not run. The last valid result is still shown.</strong>
            <ul>
              {errors.map((e) => (
                <li key={e}>{e}</li>
              ))}
            </ul>
          </div>
        )}
        <div className="btn-row">
          <button type="button" className="btn btn-primary" onClick={runCode} disabled={loading}>
            {loading ? 'Running…' : 'Run'}
          </button>
          <button type="button" className="btn btn-secondary" onClick={discardEdits} disabled={!dirty && errors.length === 0}>
            Discard edits
          </button>
        </div>

        <div className="lm-dev-head">
          <span className="lm-dev-label">Formulas</span>
          <span className="small muted">Read-only · Select a formula to highlight its result.</span>
        </div>
        <div className="lm-dev-formulas" role="group" aria-label="Formulas, read-only">
          {FORMULAS.map((f) => (
            <button
              key={f.id}
              type="button"
              className="lm-dev-line"
              aria-pressed={highlight === f.id}
              onClick={() => onHighlight(highlight === f.id ? null : f.id)}
            >
              <code>{f.code}</code>
              <code className="lm-dev-value"># {values[f.id]}</code>
            </button>
          ))}
        </div>
        <p className="small lm-dev-note" aria-live="polite">
          {!r
            ? loading
              ? 'Calculating…'
              : 'Run or Calculate to fill in the results.'
            : highlight
              ? `Highlighted in Results: ${resultLabel(highlight, level)}.`
              : 'Select a formula to highlight its result.'}
        </p>

        {runs.prev && runs.cur ? (
          <RunComparison prev={runs.prev} cur={runs.cur} />
        ) : (
          <p className="small muted">Run twice with different values to compare the two runs here.</p>
        )}

        <BloomTask key={resetSignal} level={level} highlight={highlight} runs={runs} onOpenDesign={onOpenDesign} />
      </div>
    </details>
  );
}

function shapes(run: Run) {
  const { d_in, d_out, rank } = run.inputs;
  return {
    B: `${formatInt(d_out)} × ${formatInt(rank)}`,
    A: `${formatInt(rank)} × ${formatInt(d_in)}`,
  };
}

function ratio(a: number, b: number) {
  const x = b / a;
  return x === 1 ? 'unchanged' : `×${Number(x.toFixed(3))}`;
}

function RunComparison({ prev, cur }: { prev: Run; cur: Run }) {
  const p = shapes(prev);
  const c = shapes(cur);
  const rows: [string, string, string, string][] = [
    ['rank', formatInt(prev.inputs.rank), formatInt(cur.inputs.rank), ratio(prev.inputs.rank, cur.inputs.rank)],
    ['B shape', p.B, c.B, ''],
    ['A shape', p.A, c.A, ''],
    [
      'trainable_params',
      formatInt(prev.results.adapter_params),
      formatInt(cur.results.adapter_params),
      ratio(prev.results.adapter_params, cur.results.adapter_params),
    ],
    [
      'upload_bytes',
      formatInt(prev.results.per_client_update_bytes),
      formatInt(cur.results.per_client_update_bytes),
      ratio(prev.results.per_client_update_bytes, cur.results.per_client_update_bytes),
    ],
  ];
  return (
    <div className="lm-dev-compare">
      <table>
        <caption className="small muted">Previous run compared with the latest run</caption>
        <thead>
          <tr>
            <th scope="col">Value</th>
            <th scope="col">Previous run</th>
            <th scope="col">Latest run</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([k, a, b, d]) => (
            <tr key={k}>
              <th scope="row">
                <code>{k}</code>
              </th>
              <td>{a}</td>
              <td>
                {b}
                {d && <span className="lm-dev-change"> {d}</span>}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const PREDICTIONS = [
  { id: 'half', label: 'They halve', factor: 0.5 },
  { id: 'quarter', label: 'They drop to a quarter', factor: 0.25 },
  { id: 'same', label: 'They stay the same', factor: 1 },
] as const;

function BloomTask({
  level,
  highlight,
  runs,
  onOpenDesign,
}: {
  level: Level;
  highlight: FormulaLine | null;
  runs: { prev: Run | null; cur: Run | null };
  onOpenDesign: () => void;
}) {
  const [found, setFound] = useState<Set<FormulaLine>>(new Set());
  const [prediction, setPrediction] = useState<string | null>(null);
  useEffect(() => {
    if (highlight) setFound((s) => (s.has(highlight) ? s : new Set(s).add(highlight)));
  }, [highlight]);

  if (level === 'beginner') {
    return (
      <section className="lm-dev-task" aria-label="Activity">
        <p className="lm-dev-bloom">Beginner · Remember and Understand</p>
        <p>Use the code to find three things.</p>
        <ul className="lm-dev-checks">
          <li data-done={found.has('trainable')}>
            <strong>What trains?</strong>{' '}
            {found.has('trainable') ? (
              <>
                The adapter matrices A and B: <code>rank * (input_dim + output_dim)</code> numbers.
              </>
            ) : (
              'Select the formula line that counts the numbers being trained.'
            )}
          </li>
          <li data-done={found.has('upload')}>
            <strong>What gets sent?</strong>{' '}
            {found.has('upload')
              ? 'Only the trained adapter, as upload_bytes per client each round.'
              : 'Select the formula line that measures what each client sends.'}
          </li>
          <li>
            <details>
              <summary>
                <strong>What stays frozen?</strong> Check your answer.
              </summary>
              The base weight matrix W stays frozen during training and is excluded from the per-round upload. That’s why neither formula counts it.
            </details>
          </li>
        </ul>
      </section>
    );
  }

  const { prev, cur } = runs;
  const halved = prev && cur && cur.inputs.rank * 2 === prev.inputs.rank;
  // The halving explanation only holds when everything except rank stayed the same.
  const othersFixed =
    prev && cur && prev.inputs.d_in === cur.inputs.d_in && prev.inputs.d_out === cur.inputs.d_out && prev.inputs.bytes_per_param === cur.inputs.bytes_per_param;
  const observed = prev && cur ? cur.results.adapter_params / prev.results.adapter_params : null;
  const predicted = PREDICTIONS.find((p) => p.id === prediction)?.factor;

  return (
    <section className="lm-dev-task" aria-label="Activity">
      {level === 'researcher' ? (
        <>
          <p className="lm-dev-bloom">Advanced · Evaluate and Create</p>
          <p>
            Choose a rank-selection rule and set a download budget. Set an energy target if your rule uses one. Test both presets and explain when your rule
            meets its constraints.
          </p>
          <button type="button" className="btn btn-secondary" onClick={onOpenDesign}>
            Open Design a FLoRIST rank-selection rule →
          </button>
        </>
      ) : (
        <>
          <p className="lm-dev-bloom">Intermediate · Apply and Analyze</p>
          <ol className="lm-dev-steps">
            <li>
              <span id="lm-dev-predict-q">
                Predict: If you halve the rank and keep the layer dimensions and bytes per parameter fixed, what happens to the trainable parameter count and upload
                size?
              </span>
              <div className="lm-dev-predict" role="radiogroup" aria-labelledby="lm-dev-predict-q">
                {PREDICTIONS.map((p) => (
                  <label key={p.id}>
                    <input type="radio" name="lm-dev-predict" checked={prediction === p.id} onChange={() => setPrediction(p.id)} /> {p.label}
                  </label>
                ))}
              </div>
            </li>
            <li>
              Start with an even rank of at least 2 and Run it. Then halve <code>rank</code>, keep the other inputs fixed, and Run again.
            </li>
            <li>Explain the change in the matrix shapes and the upload size.</li>
          </ol>
        </>
      )}
      {level === 'student' && halved && !othersFixed && (
        <p className="lm-dev-feedback" aria-live="polite">
          Rank halved, but input_dim, output_dim or bytes_per_param changed too, so this is not a fair comparison. Keep them fixed and run again.
        </p>
      )}
      {level === 'student' && halved && othersFixed && observed !== null && (
        <p className="lm-dev-feedback" aria-live="polite">
          {predicted === undefined ? 'Rank halved. ' : Math.abs(predicted - observed) < 1e-9 ? 'Your prediction matches. ' : 'Not what you predicted. '}
          Only the rank side of A and B shrinks: B goes from {shapes(prev).B} to {shapes(cur).B} and A from {shapes(prev).A} to {shapes(cur).A}. Both formulas
          are proportional to rank, so trainable_params and upload_bytes both change by {ratio(prev.results.adapter_params, cur.results.adapter_params)}.
        </p>
      )}
    </section>
  );
}
