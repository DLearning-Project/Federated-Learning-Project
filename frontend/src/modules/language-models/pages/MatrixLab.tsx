import { useState, type ReactNode } from 'react';
import { useLab } from '../lab/LabContext';
import { componentValues, PRESETS } from '../lab/rankRule';
import { RankRuleLab } from '../lab/RankRuleLab';
import { M, MathBlock } from '../lab/Math';
import { HowItWorks } from '../lab/HowItWorks';
import { usePublishTutor } from '../lab/tutorContext';

const METHODS = ['FedIT', 'FLoRA', 'FFA-LoRA', 'FLoRIST'] as const;
type Method = (typeof METHODS)[number];

const lessons: Record<Method, { detail: string; code: string }> = {
  FedIT: {
    detail: 'Average A and B separately. An off-diagonal cell shows what happens when one client’s B multiplies another client’s A.',
    code: 'B_global = w * B1 + (1 - w) * B2\nA_global = w * A1 + (1 - w) * A2\nupdate = B_global @ A_global',
  },
  FLoRA: {
    detail: 'Join the B columns and stack the weighted A rows. Multiplication pairs each client’s own factors and preserves the weighted sum.',
    code: 'B_global = hstack([B1, B2])\nA_global = vstack([w * A1, (1 - w) * A2])\nupdate = B_global @ A_global',
  },
  'FFA-LoRA': {
    detail: 'Both clients share the frozen A shown here. Only B is sent each round after setup. The weighted average of B gives the exact weighted update for these inputs.',
    code: 'B_global = w * B1 + (1 - w) * B2\nA_global = A_shared\nupdate = B_global @ A_shared',
  },
  FLoRIST: {
    detail: 'Start with the same weighted stack as FLoRA. This preset produces a diagonal update, so its singular values are the two diagonal values in descending order.',
    code: 'energy = cumsum(singular_values ** 2) / sum(singular_values ** 2)\np = searchsorted(energy, target) + 1\nupdate = B_global[:, :p] @ A_global[:p, :]',
  },
};

// Simpler server card (Intermediate): only what the How it works definition does not already say.
const simpleDetail: Record<Method, string> = {
  FedIT: 'An off-diagonal cell shows what happens when one client’s B multiplies another client’s A.',
  FLoRA: 'Multiplication pairs each client’s own factors, so the result equals the weighted sum.',
  'FFA-LoRA': 'Only B is sent each round after setup. For these inputs, the weighted average of B gives the exact weighted update.',
  FLoRIST: 'This preset produces a diagonal update, so its singular values are the two diagonal values in descending order.',
};

// Intermediate wording: one equation and one takeaway per method (Compare methods only).
const midRule: Record<Method, { tex: string; takeaway: string }> = {
  FedIT: {
    tex: String.raw`\Delta W_{\text{FedIT}} = \Big(\sum_k w_k B_k\Big)\Big(\sum_k w_k A_k\Big)`,
    takeaway: 'Multiplying the averages pairs factors from different clients, so the output generally differs from the exact weighted update.',
  },
  FLoRA: {
    tex: String.raw`[\,B_1\;B_2\,]\begin{bmatrix} w\,A_1 \\ (1-w)\,A_2 \end{bmatrix} = \sum_k w_k B_k A_k`,
    takeaway: 'Each client’s B stays paired with its own A. The cost is a wider adapter: its rank is the sum of the client ranks.',
  },
  'FFA-LoRA': {
    tex: String.raw`\Delta W_{\text{FFA}} = \Big(\sum_k w_k B_k\Big) A_{\text{shared}}`,
    takeaway: 'Because A is shared, averaging B is exact for these inputs, and each client downloads only B.',
  },
  FLoRIST: {
    tex: String.raw`\Delta W_p = \sum_{i \le p} \sigma_i u_i v_i^\top,\quad p = \min\Big\{p : \tfrac{\sum_{i \le p}\sigma_i^2}{\sum_i \sigma_i^2} \ge \tau\Big\}`,
    takeaway: 'p is the smallest rank whose retained energy meets the target τ.',
  },
};

export type CodeRow = [code: string, value?: string];

export function CodeRows({ label, rows }: { label: string; rows: CodeRow[] }) {
  return (
    <section className="lm-work-dev-section" aria-label={label}>
      <h3 className="lm-dev-label">{label}</h3>
      <ol className="lm-dev-formulas lm-work-dev-rows">
        {rows.map(([code, value], i) => <li key={i} className="lm-dev-line">
          <code>{code}</code>
          {value && <code className="lm-dev-value"># {value}</code>}
        </li>)}
      </ol>
    </section>
  );
}

export function Matrix({ name, values, row, column, onSelect, tone, caption }: {
  name: string;
  values: number[][];
  row?: number;
  column?: number;
  onSelect?: (row: number, column: number) => void;
  /** Client styling shared with How it works: c1 solid yellow, c2 hatched orange, shared dashed neutral. */
  tone?: 'c1' | 'c2' | 'shared';
  /** Label shown under a toned matrix, e.g. B₁ 2×1. */
  caption?: ReactNode;
}) {
  if (tone) {
    return (
      <figure className="lm-work-matrix lm-work-tone" data-tone={tone}>
        <table aria-label={name}><tbody>
          {values.map((entries, i) => <tr key={i}>{entries.map((value, j) => <td key={j}><span>{Number(value.toFixed(3))}</span></td>)}</tr>)}
        </tbody></table>
        <figcaption className="small">{caption}</figcaption>
      </figure>
    );
  }
  return (
    <div className="lm-work-matrix">
      <p className="lm-work-matrix-head"><strong>{name}</strong> <span className="small muted">{values.length} × {values[0].length}</span></p>
      <table aria-label={name}><tbody>
        {values.map((entries, i) => (
          <tr key={i}>{entries.map((value, j) => {
            const selected = (row === undefined || row === i) && (column === undefined || column === j)
              && (row !== undefined || column !== undefined);
            const label = Number(value.toFixed(3));
            return <td key={j} data-highlight={selected}>{onSelect ? (
              <button type="button" aria-pressed={selected} aria-label={`Row ${i + 1}, column ${j + 1}: ${label}`} onClick={() => onSelect(i, j)}>{label}</button>
            ) : label}</td>;
          })}</tr>
        ))}
      </tbody></table>
    </div>
  );
}

export function MatrixLab({ design }: { design: boolean }) {
  const { setPage, level } = useLab();
  // Beginner Compare methods gets its own wording and layout; Design a FLoRIST rank-selection rule and the other levels are unchanged.
  const novice = !design && level === 'beginner';
  const mid = !design && level === 'student';
  // Server card only: Advanced gets the detailed card (equations, exact-update comparison, FLoRIST detail); Intermediate gets the simpler one.
  const rich = !design && level === 'researcher';
  const [method, setMethod] = useState<Method>('FedIT'); // FedIT first: the simplest server, the baseline the others improve on
  const [weight, setWeight] = useState(50);
  const [target, setTarget] = useState(design ? 90 : 75);
  const [fixed, setFixed] = useState(false);
  const [rank, setRank] = useState(1);
  const [variant, setVariant] = useState(false);
  const [cell, selectCell] = useState([0, 0]);
  const [row, column] = cell;
  // Share the live settings with Ask the LoRA tutor (the server recomputes the values).
  usePublishTutor('compare', { method, weight, target });

  const w = weight / 100;
  const strength = PRESETS[variant ? 1 : 0].strength;
  const diagonal = componentValues(w, strength);
  const order = diagonal[0] >= diagonal[1] ? [0, 1] : [1, 0];
  const energy = diagonal[order[0]] ** 2 / (diagonal[0] ** 2 + diagonal[1] ** 2);
  const referenceRank = energy >= target / 100 ? 1 : 2;
  const p = design && fixed ? rank : referenceRank;
  const shared = method === 'FFA-LoRA';
  const clientA = [[4, 0], shared ? [4, 0] : [0, strength]];
  const basis = [[1, 0], [0, 1]];
  let B = basis;
  let A = [[diagonal[0], 0], [0, diagonal[1]]];
  if (method === 'FedIT') {
    B = [[w], [1 - w]];
    A = [[diagonal[0], diagonal[1]]];
  } else if (shared) {
    B = [[w], [1 - w]];
    A = [[4, 0]];
  } else if (method === 'FLoRIST') {
    const kept = order.slice(0, p);
    B = basis.map((entries) => kept.map((index) => entries[index]));
    A = kept.map((index) => basis[index].map((entry) => entry * diagonal[index]));
  }
  const terms = B[row].map((entry, index) => entry * A[index][column]);
  const output = B.map((entries) => [0, 1].map((j) => entries.reduce((sum, entry, k) => sum + entry * A[k][j], 0)));
  const expected = shared ? [[4 * w, 0], [4 * (1 - w), 0]] : [[diagonal[0], 0], [0, diagonal[1]]];
  const error = Math.hypot(...output.flatMap((entries, i) => entries.map((entry, j) => entry - expected[i][j])));
  const bytes = 2 * (B.length * B[0].length + (shared ? 0 : A.length * A[0].length));
  const retained = p === 1 ? energy * 100 : 100;
  const fmt = (value: number) => Number(value.toFixed(3));

  // Developer View rows for Compare methods: live inputs, then one calculation per row.
  const list = (values: number[]) => `[${values.map(fmt).join(', ')}]`;
  const shape = (m: number[][]) => `${m.length} × ${m[0].length}`;
  const codeInputs: CodeRow[] = [['w = ' + fmt(w), 'client 1 weight']];
  if (method === 'FLoRIST') codeInputs.push(['target = ' + fmt(target / 100), 'energy target']);
  const codeCalc: CodeRow[] = [['v = 1 - w', `${fmt(1 - w)}, client 2 weight`]];
  const payload: CodeRow[] = [
    [shared ? 'n = B_avg.size' : method === 'FLoRIST' ? 'n = B_p.size + A_p.size' : method === 'FedIT' ? 'n = B_avg.size + A_avg.size' : 'n = B.size + A.size', `${bytes / 2} parameters${shared ? ', B only' : ''}`],
    ['download = 2 * n', `${bytes} bytes per client`],
  ];
  if (method === 'FedIT') {
    codeCalc.push(
      ['B_avg = w * B1 + v * B2', shape(B)],
      ['A_avg = w * A1 + v * A2', shape(A)],
      ['update = B_avg @ A_avg', `error ${fmt(error)}`],
    );
  } else if (method === 'FLoRA') {
    codeCalc.push(
      ['B = hstack([B1, B2])', shape(B)],
      ['wA1 = w * A1'],
      ['vA2 = v * A2'],
      ['A = vstack([wA1, vA2])', shape(A)],
      ['update = B @ A', `error ${fmt(error)}`],
    );
  } else if (shared) {
    codeCalc.push(
      ['A = A_shared', 'frozen, sent once at setup'],
      ['B_avg = w * B1 + v * B2', shape(B)],
      ['update = B_avg @ A', `error ${fmt(error)}`],
    );
  } else {
    const sv = order.map((index) => diagonal[index]);
    const squared = sv.map((value) => value ** 2);
    const total = squared[0] + squared[1];
    const running = [squared[0], total];
    const cumulative = running.map((value) => value / total);
    codeCalc.push(
      ['B = hstack([B1, B2])', '2 × 2'],
      ['wA1 = w * A1'],
      ['vA2 = v * A2'],
      ['A = vstack([wA1, vA2])', '2 × 2'],
      ['full = B @ A', 'exact weighted update'],
      ['U, s, Vt = svd(full)', `singular values ${list(sv)}`],
      ['squared = s ** 2', list(squared)],
      ['running = cumsum(squared)', list(running)],
      ['total = squared.sum()', String(fmt(total))],
      ['energy = running / total', list(cumulative)],
      ['below = energy < target', `[${cumulative.map((value) => (value < target / 100 ? 'True' : 'False')).join(', ')}]`],
      ['p = below.sum() + 1', `selected rank ${p}`],
      ['B_p = U[:, :p] * s[:p]', shape(B)],
      ['A_p = Vt[:p]', shape(A)],
      ['update = B_p @ A_p', `retains ${fmt(retained)}%, error ${fmt(error)}`],
    );
  }
  codeCalc.push(...payload);

  return (
    <section className={`lm-stack lm-matrix-lab${design ? '' : ' lm-compare'}${novice ? ' lm-novice' : ''}${mid ? ' lm-mid' : ''}`}>
      <header>
        <h1>{design ? 'Design a FLoRIST rank-selection rule' : 'How does the server combine updates?'}</h1>
        <p>{mid ? 'Compare four ways to combine two rank-1 LoRA adapters. Change the client weights, then select an output cell to trace the calculation.' : novice ? 'Two clients send small LoRA adapters. Pick a method to see how the server combines them and what each client downloads.' : design ? 'Keep as much of the update as your target requires while minimizing the download. Test your rule on both presets.' : 'Start with two rank-one adapters. Change the aggregation method or client weights, then select an output cell to trace the calculation.'}</p>
      </header>
      {!design && <div className="segmented" role="group" aria-label="Aggregation method">
        {METHODS.map((name) => <button type="button" key={name} aria-pressed={method === name} onClick={() => setMethod(name)}>{name}</button>)}
      </div>}
      {!design && <HowItWorks method={method} weight={weight} p={p} target={target} retained={retained} singular={order.map((index) => diagonal[index])} d={clientA[0].length} r={1} />}
      <div className="lm-workspace">
        <div className="lm-stack">
          <div className="card lm-work-card">
            <h2>Clients upload to the server</h2>
            {mid ? <>
              <p className="small lm-work-setup">2 × 2 weight matrix · local adapter rank 1 · LoRA scale 1</p>
              {shared && <p className="small lm-work-flag" role="note"><strong>Different inputs for FFA-LoRA:</strong> both clients use the same frozen A = [4, 0], so client 2’s A changes from [0, {strength}].</p>}
            </> : novice ? <>
              <p>Each client has a small adapter made of two matrices, A and B.</p>
              <p className="small lm-work-setup"><strong>Example setup:</strong> 2 × 2 weight matrix · LoRA rank 1 · scaling factor 1</p>
            </> : <p className="small muted">Explore how the server aggregates LoRA adapters from two clients using a 2 × 2 weight matrix, a LoRA rank of 1, and a scaling factor of 1.</p>}
            <div className="lm-work-clients">
              {basis.map((entries, i) => <section key={i} className="lm-work-client">
                <h3>Client {i + 1} · {i ? 100 - weight : weight}% weight</h3>
                <div className="lm-work-factors">
                  {design ? <>
                    <Matrix name="B" values={entries.map((entry) => [entry])} />
                    <Matrix name={shared ? 'A · frozen' : 'A'} values={[clientA[i]]} />
                  </> : <>
                    {/* Same colours, pattern and tall B / wide A shapes as How it works. */}
                    <Matrix name={`B${i + 1}`} tone={i ? 'c2' : 'c1'} values={entries.map((entry) => [entry])}
                      caption={<>B<sub>{i + 1}</sub> {entries.length}×1</>} />
                    <Matrix name={shared ? 'Shared, frozen A' : `A${i + 1}`} tone={shared ? 'shared' : i ? 'c2' : 'c1'} values={[clientA[i]]}
                      caption={shared ? <>Shared, frozen A · 1×{clientA[i].length}</> : <>A<sub>{i + 1}</sub> 1×{clientA[i].length}</>} />
                  </>}
                  {novice && shared && <p className="small lm-work-ffa">Shared A is fixed · Each client sends only B</p>}
                </div>
                {!(novice && shared) && <p className="small muted">Uploads {shared ? 'B' : 'A and B'}</p>}
              </section>)}
            </div>
            {mid ? <label className="lm-work-control">
              <span className="lm-work-control-head"><span>Client weights</span><output className="small">Client 1: <M tex="w" /> = {fmt(w)} · Client 2: <M tex="1-w" /> = {fmt(1 - w)}</output></span>
              <input type="range" min="10" max="90" step="5" value={weight} aria-valuetext={`Client 1 weight w = ${fmt(w)}, client 2 weight 1 minus w = ${fmt(1 - w)}`} onChange={(event) => setWeight(Number(event.target.value))} />
            </label> : novice ? <label className="lm-work-control">
              <span className="lm-work-control-head"><span>How much each client counts</span><output className="small">Client 1: {weight}% · Client 2: {100 - weight}%</output></span>
              <input type="range" min="10" max="90" step="5" value={weight} aria-valuetext={`Client 1: ${weight}%, Client 2: ${100 - weight}%`} onChange={(event) => setWeight(Number(event.target.value))} />
            </label> : <label className="lm-work-control">Client 1 weight · {weight}%
              <input type="range" min="10" max="90" step="5" value={weight} onChange={(event) => setWeight(Number(event.target.value))} />
            </label>}
          </div>
          <div className={`card lm-work-card${rich ? ' lm-rich' : ''}`}>
            <h2>{novice ? `How the ${method} server combines them` : `${method} server`}</h2>
            {rich ? <>
              <MathBlock tex={midRule[method].tex} />
              <p>{midRule[method].takeaway}</p>
              {shared && <p className="small lm-work-flag" role="note"><strong>Different inputs:</strong> this method uses the shared, frozen A for both clients, so its inputs differ from the other three methods.</p>}
            </> : design ? <p>{lessons[method].detail}</p> : !novice && <p>{simpleDetail[method]}</p>}
            {novice && method === 'FLoRIST' && <div className="lm-work-controls lm-flo">
              <div className="lm-flo-stats">
                <label className="lm-work-control">Energy target · {target}%
                  <input type="range" min="50" max="100" value={target} onChange={(event) => setTarget(Number(event.target.value))} />
                </label>
                <div><span className="small">Energy retained</span><strong>{fmt(retained)}%</strong></div>
                <div><span className="small">Components kept</span><strong>{p} of 2</strong></div>
              </div>
              <ol className="lm-flo-bars">
                {order.map((index, i) => <li key={index} data-kept={i < p}>
                  <span className="small">Component {i + 1}</span>
                  <span className="lm-flo-track"><span className="lm-flo-bar" style={{ width: `${(diagonal[index] / diagonal[order[0]]) * 100}%` }} /></span>
                  <span className="small lm-flo-tag">{fmt(diagonal[index])} · {i < p ? 'Kept' : 'Discarded'}</span>
                </li>)}
              </ol>
              {weight === 50 && <p className="small lm-work-try">Try raising the target from 75% to 90%. What happens to the download?</p>}
            </div>}
            {rich && method === 'FLoRIST' && <div className="lm-work-controls lm-flo">
              <div className="lm-flo-stats">
                <label className="lm-work-control"><span>Energy target <M tex="\tau" /> · {target}%</span>
                  <input type="range" min="50" max="100" value={target} onChange={(event) => setTarget(Number(event.target.value))} />
                </label>
                <div><span className="small">Actual energy retained</span><strong>{fmt(retained)}%</strong></div>
                <div><span className="small">Selected rank <M tex="p" /></span><strong>{p}</strong></div>
              </div>
              <p className="small">
                Singular values {fmt(diagonal[order[0]])} and {fmt(diagonal[order[1]])} give the first component{' '}
                <M tex={`${fmt(diagonal[order[0]])}^2/(${fmt(diagonal[order[0]])}^2+${fmt(diagonal[order[1]])}^2)=${fmt(energy * 100)}\\%`} /> of the energy.
              </p>
              <ol className="lm-flo-bars">
                {order.map((index, i) => <li key={index} data-kept={i < p}>
                  <span className="small"><M tex={`\\sigma_${i + 1}`} /></span>
                  <span className="lm-flo-track"><span className="lm-flo-bar" style={{ width: `${(diagonal[index] / diagonal[order[0]]) * 100}%` }} /></span>
                  <span className="small lm-flo-tag">{fmt(diagonal[index])} · {i < p ? 'Kept' : 'Discarded'}</span>
                </li>)}
              </ol>
              {weight === 50 && <p className="small lm-work-try">Raise the target from 75% to 90%. The first component alone holds 80%, so <M tex="p" /> rises from 1 to 2 and the download from 8 to 16 bytes.</p>}
            </div>}
            {!novice && !rich && method === 'FLoRIST' && <div className="lm-work-controls">
              <label className="lm-work-control">Energy target · {target}%
                <input type="range" min="50" max="100" value={target} onChange={(event) => setTarget(Number(event.target.value))} />
              </label>
              {design && <>
                <label>Preset <select value={variant ? 'balanced' : 'uneven'} onChange={(event) => setVariant(event.target.value === 'balanced')}>
                  {PRESETS.map((preset) => <option key={preset.id} value={preset.id}>{preset.label}</option>)}
                </select></label>
                <label>Rule <select value={fixed ? 'fixed' : 'energy'} onChange={(event) => setFixed(event.target.value === 'fixed')}>
                  <option value="energy">Smallest rank that meets the target</option><option value="fixed">My fixed rank</option>
                </select></label>
                {fixed && <label>Fixed rank <select value={rank} onChange={(event) => setRank(Number(event.target.value))}>
                  <option value="1">1</option><option value="2">2</option>
                </select></label>}
              </>}
              <ol className="lm-work-spectrum">
                {order.map((index, i) => <li key={index}><strong>Component {i + 1}</strong>
                  <meter min={0} max={diagonal[order[0]]} value={diagonal[index]} aria-label={`Component ${i + 1} singular value`} />
                  <span>{fmt(diagonal[index])} · {i < p ? 'kept' : 'dropped'}</span>
                </li>)}
              </ol>
            </div>}
            {rich && <p className="lm-work-hint">
              <strong>Select a cell in the method output to trace it.</strong> The matching cell of the exact weighted update is highlighted too.
              {method === 'FedIT' && <> Example: FedIT’s top-right cell. At 50/50 weights the method gives 0.5 and the exact update gives 0.</>}
            </p>}
            {rich ? <>
              <div className="lm-work-factors">
                <Matrix name="Global B" values={B} row={row} />
                <span aria-hidden>×</span>
                <Matrix name="Global A" values={A} column={column} />
              </div>
              <div className="lm-work-compare">
                <Matrix name="Method output" values={output} row={row} column={column} onSelect={(i, j) => selectCell([i, j])} />
                <Matrix name="Exact weighted update" values={expected} row={row} column={column} />
              </div>
              <p className="small" aria-live="polite">
                Cell ({row + 1}, {column + 1}) · method: {B[row].map((entry, k) => `${fmt(entry)} × ${fmt(A[k][column])}`).join(' + ')} = {fmt(output[row][column])} · exact: {fmt(expected[row][column])} · difference: {fmt(output[row][column] - expected[row][column])}
              </p>
            </> : <>
            {novice && <p className="lm-work-hint">
              <strong>Select a number in the output to see how it was calculated.</strong>
              {method === 'FedIT' && <> Try the top-right cell to see factors from different clients multiply.</>}
            </p>}
            <div className="lm-work-factors">
              <Matrix name="Global B" values={B} row={row} />
              <span aria-hidden>×</span>
              <Matrix name="Global A" values={A} column={column} />
              <span aria-hidden>=</span>
              <Matrix name="Global update" values={output} row={row} column={column} onSelect={(i, j) => selectCell([i, j])} />
            </div>
            <p className="small" aria-live="polite">
              Cell ({row + 1}, {column + 1}) · {B[row].map((entry, k) => `${fmt(entry)} × ${fmt(A[k][column])}`).join(' + ')} = {fmt(terms.reduce((sum, entry) => sum + entry, 0))}
            </p>
            </>}
            {rich ? <>
              <dl className="lm-work-metrics" aria-live="polite">
                <div><dt>Returned factor width</dt><dd>{B[0].length}</dd></div>
                <div><dt>Error vs. exact update</dt><dd>{fmt(error)}</dd></div>
                <div><dt>Download per client</dt><dd>{bytes} bytes</dd></div>
              </dl>
            </> : novice ? <>
              <h3 className="lm-work-results-title">What each client gets back</h3>
              <dl className="lm-work-metrics" aria-live="polite">
                <div><dt>Download per client</dt><dd>{bytes} bytes</dd></div>
                <div><dt>Difference from the exact update</dt><dd>{fmt(error)}</dd></div>
                <div><dt>Adapter width</dt><dd>{B[0].length}</dd></div>
              </dl>
            </> : <>
              <dl className="lm-work-metrics" aria-live="polite">
                <div><dt>Adapter width</dt><dd>{B[0].length}</dd></div>
                <div><dt>Update error</dt><dd>{fmt(error)}</dd></div>
                <div><dt>Download per client</dt><dd>{bytes} bytes</dd></div>
              </dl>
              {design && <p className="small muted">Error is the Frobenius distance from the weighted sum. Download assumes two bytes per parameter.</p>}
            </>}
            {design && <p aria-live="polite"><strong>{retained >= target ? 'Meets the target.' : 'Below the target.'}</strong> Your rule retains {fmt(retained)}% and sends {bytes} bytes. The reference rule sends {referenceRank * 8} bytes at rank {referenceRank}. Can you explain the tradeoff on both presets?</p>}
          </div>
        </div>
        {design ? <details className="card lm-work-card lm-work-code">
          <summary>Developer View</summary>
          <p className="small muted">Read the equivalent code for this example. The controls update its inputs and the matrices show the result.</p>
          <pre><code>{`w = ${w}\n`}{method === 'FLoRIST' && `target = ${target / 100}\n`}{fixed
            ? `p = ${rank}\nupdate = B_global[:, :p] @ A_global[:p, :]`
            : lessons[method].code}</code></pre>
          <RankRuleLab weight={weight} target={target} />
          <p><strong>Inspect the multiplication.</strong> Select a cell in the global update to highlight its input row and column and see the products that add up to it.</p>
        </details> : <details className="card lm-dev lm-work-dev lm-work-code-wide">
          <summary>{novice ? 'See the calculation in code' : 'Developer View'} <span className="lm-dev-tag">Python-style</span></summary>
          <div className="lm-dev-body">
            <p className="small muted">Read-only. The sliders change the current inputs, and each calculation row shows its live result for this example.</p>
            <CodeRows label="Current inputs" rows={codeInputs} />
            <CodeRows label="Calculation" rows={codeCalc} />
            {!mid && <p className="small"><strong>Inspect the multiplication.</strong> Select a cell in the global update to highlight its input row and column and see the products that add up to it.</p>}
            <div><button type="button" className="btn btn-secondary" onClick={() => setPage(3)}>Design a FLoRIST rank-selection rule</button></div>
          </div>
        </details>}
      </div>
    </section>
  );
}
