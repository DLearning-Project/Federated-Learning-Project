import { useState } from 'react';

import { useLab } from '../lab/LabContext';
import { usePublishTutor } from '../lab/tutorContext';
import { M, MathBlock } from '../lab/Math';
import { chooseRank, componentValues, downloadBytes, LAYER, PRESETS, retainedEnergy, RULES, VALID_RANKS, type PresetId, type RuleId, type RuleResult } from '../lab/rankRule';
import { CodeRows, Matrix, type CodeRow } from './MatrixLab';

/**
 * Design a FLoRIST rank-selection rule: choose a rank rule, test it on the two 2 × 2 presets, and explain the tradeoff.
 * One set of settings drives every result, the matrix preview and the Developer View (results are live).
 */

const WEIGHT = 50; // the first experiment uses 50/50 client weights
const FIRST = { rule: 'smallest-target-fit' as RuleId, target: 75, budget: 12, baseline: 2 };
const RULE_TEXT: Record<RuleId, { label: string; help: string }> = {
  'smallest-target-fit': {
    label: 'Smallest rank that meets the energy target',
    help: 'If no affordable rank meets the target, use the largest rank the budget allows.',
  },
  'largest-fit': {
    label: 'Largest rank that fits the budget',
    help: 'Uses the most components the budget allows.',
  },
};

const pct = (x: number) => `${Math.round(x * 100)}%`;
const fmt = (x: number) => Number(x.toFixed(3));

function sortedValues(strength: number) {
  return [...componentValues(WEIGHT / 100, strength)].sort((a, b) => b - a);
}

/** One verdict per example; separates "nothing fits" from "fits but misses the target" (the fallback). */
function verdict(result: RuleResult) {
  if (result.rank === null) return { tone: 'bad', text: 'No rank fits the budget' };
  if (!result.meetsTarget) return { tone: 'warn', text: `Rank ${result.rank} fits the budget but misses the energy target` };
  return { tone: 'good', text: `Rank ${result.rank} meets the energy target within the budget` };
}

export function DesignLab() {
  const { level } = useLab();
  const [rule, setRule] = useState<RuleId>(FIRST.rule);
  const [target, setTarget] = useState(FIRST.target); // percent
  const [budget, setBudget] = useState(FIRST.budget); // bytes per client
  const [baseline, setBaseline] = useState(FIRST.baseline);
  const [preview, setPreview] = useState<PresetId>('uneven');
  const [cell, selectCell] = useState([0, 0]);
  usePublishTutor('design', { rule, target, budget, baseline: baseline as 1 | 2, preview });
  const atFirst = rule === FIRST.rule && target === FIRST.target && budget === FIRST.budget && baseline === FIRST.baseline;

  const results = PRESETS.map((preset) => {
    const values = sortedValues(preset.strength);
    return { preset, values, mine: chooseRank(rule, values, budget, target / 100) };
  });
  const [uneven, balanced] = results;
  const shown = results.find((r) => r.preset.id === preview)!;

  // Matrix preview for the selected preset: the update produced by the learner's rule.
  const strength = shown.preset.strength;
  const diagonal = componentValues(WEIGHT / 100, strength);
  const order = diagonal[0] >= diagonal[1] ? [0, 1] : [1, 0];
  const basis = [[1, 0], [0, 1]];
  const clientA = [[4, 0], [0, strength]];
  const kept = order.slice(0, shown.mine.rank ?? 0);
  const B = basis.map((row) => kept.map((k) => row[k]));
  const A = kept.map((k) => basis[k].map((x) => x * diagonal[k]));
  const output = basis.map((_, i) => [0, 1].map((j) => kept.reduce((s, _k, n) => s + B[i][n] * A[n][j], 0)));
  const [row, column] = cell;

  const sigma = (v: number[]) => v.map(fmt).join(', ');
  const square = (v: number[]) => `${fmt(v[0])}^2/(${fmt(v[0])}^2+${fmt(v[1])}^2)`;
  const affordable = uneven.mine.affordable;
  const explain = level === 'beginner' ? (
    <p>
      <strong>Why rank 1 keeps different amounts:</strong> rank 1 keeps only the largest component. In Uneven, that component is bigger than the other,
      so it holds {pct(retainedEnergy(uneven.values, 1))} of the update. In Balanced, the two components are the same size, so it holds only {pct(retainedEnergy(balanced.values, 1))}.
    </p>
  ) : level === 'student' ? (
    <p>
      <strong>Energy retained from singular values:</strong> rank <M tex="p" /> keeps <M tex="\textstyle\sum_{i\le p}\sigma_i^2 \,/\, \sum_i \sigma_i^2" />.
      For Uneven, <M tex={`\\sigma = ${sigma(uneven.values)}`} /> and rank 1 keeps <M tex={`${square(uneven.values)}=${Math.round(retainedEnergy(uneven.values, 1) * 100)}\\%`} />.
      For Balanced, <M tex={`\\sigma = ${sigma(balanced.values)}`} /> and rank 1 keeps <M tex={`${square(balanced.values)}=${Math.round(retainedEnergy(balanced.values, 1) * 100)}\\%`} />.
    </p>
  ) : (
    <div>
      <strong>Download bytes and affordable ranks:</strong> each client downloads <M tex="B" /> and <M tex="A" /> at rank <M tex="r" />, two bytes per parameter:
      <MathBlock tex={`\\text{bytes}(r) = r\\,(d_{in}+d_{out})\\cdot ${LAYER.bytesPerParam} = r\\,(${LAYER.rows}+${LAYER.cols})\\cdot ${LAYER.bytesPerParam} = ${downloadBytes(1)}r`} />
      A rank is affordable when <M tex={`${downloadBytes(1)}r \\le ${budget}`} />, so the affordable ranks are{' '}
      {affordable.length ? <strong>{affordable.map((r) => `${r} (${downloadBytes(r)} bytes)`).join(' and ')}</strong> : <strong>none: rank 1 already needs {downloadBytes(1)} bytes</strong>}.
    </div>
  );

  // Developer View: how the current rule picks a rank under the budget, from the same values as the cards.
  const ruleCode = rule === 'smallest-target-fit' ? 'smallest_meeting_target' : 'largest_fitting_budget';
  const goal = `${target}%`;
  const ranks = (list: number[]) => `[${list.join(', ')}]`;
  const settings: CodeRow[] = [
    [`rule = "${ruleCode}"`, RULE_TEXT[rule].label],
    [`energy_target = ${target / 100}`, goal],
    [`budget_bytes = ${budget}`, 'per client'],
    [`fits = [r for r in (1, 2) if ${downloadBytes(1)} * r <= budget_bytes]`,
      `${VALID_RANKS.map((r) => `rank ${r}: ${downloadBytes(r)} bytes`).join(', ')} → ${ranks(affordable)}`],
  ];
  const decision = (values: number[], mine: RuleResult): CodeRow[] => {
    const energies = VALID_RANKS.map((r) => retainedEnergy(values, r));
    const meets = VALID_RANKS.filter((_r, i) => energies[i] >= target / 100 - 1e-12);
    const rows: CodeRow[] = [
      [`s = ${ranks(values.map(fmt))}`, 'singular values'],
      ['energy = cumsum(s ** 2) / sum(s ** 2)', energies.map((e, i) => `rank ${i + 1}: ${pct(e)}`).join(', ')],
      ['meets = [r for r in (1, 2) if energy[r - 1] >= energy_target]', ranks(meets)],
    ];
    if (rule === 'smallest-target-fit') {
      rows.push(['rank = min((r for r in fits if r in meets), default=max(fits, default=None))',
        mine.rank === null ? `No rank selected: rank 1 needs ${downloadBytes(1)} bytes, over the ${budget}-byte budget`
          : mine.fallback ? `${mine.rank}: fallback, no affordable rank reaches ${goal}, so the largest affordable rank (${pct(mine.energy!)})`
          : `${mine.rank}: smallest affordable rank that keeps at least ${goal} (${pct(mine.energy!)})`]);
    } else {
      rows.push(['rank = max(fits, default=None)',
        mine.rank === null ? `No rank selected: rank 1 needs ${downloadBytes(1)} bytes, over the ${budget}-byte budget` : `${mine.rank}: largest affordable rank`]);
      if (mine.rank !== null) rows.push(['meets_target = energy[rank - 1] >= energy_target',
        `${mine.meetsTarget ? 'True' : 'False'}: ${pct(mine.energy!)} ${mine.meetsTarget ? 'meets' : 'misses'} the ${goal} target`]);
    }
    return rows;
  };

  return (
    <section className="lm-stack lm-matrix-lab lm-design">
      <header>
        <h1>Design a FLoRIST rank-selection rule</h1>
        <p>Choose a rule for how many components the server keeps. Compare how much each example retains and how many bytes each client downloads.</p>
      </header>

      <div className="card lm-design-controls">
        <div className="lm-design-first">
          <p><strong>First experiment:</strong> Start with a 75% energy target and a 12-byte budget. Raise the budget to 16 bytes. Which example now meets the target?</p>
          <button type="button" className="btn btn-secondary" onClick={() => { setRule(FIRST.rule); setTarget(FIRST.target); setBudget(FIRST.budget); setBaseline(FIRST.baseline); }} disabled={atFirst}>
            {atFirst ? 'First experiment loaded' : 'Load first experiment'}
          </button>
        </div>
        <div className="lm-design-fields">
          <fieldset className="lm-design-field lm-design-rule">
            <legend>Rule</legend>
            <div className="segmented" role="group" aria-label="Rule">
              {RULES.map((r) => <button key={r.id} type="button" aria-pressed={rule === r.id} onClick={() => setRule(r.id)}>{RULE_TEXT[r.id].label}</button>)}
            </div>
            <p className="small muted">{RULE_TEXT[rule].help}</p>
          </fieldset>
          <label className="lm-design-field lm-work-control">
            <span className="lm-work-control-head"><span>Energy target</span><output>{target}%</output></span>
            <input type="range" min="50" max="100" step="5" value={target} aria-valuetext={`${target}%`} onChange={(e) => setTarget(Number(e.target.value))} />
          </label>
          <label className="lm-design-field lm-work-control">
            <span className="lm-work-control-head"><span>Download budget per client</span><output>{budget} bytes</output></span>
            <input type="range" min="0" max="24" step="2" value={budget} aria-valuetext={`${budget} bytes`} onChange={(e) => setBudget(Number(e.target.value))} />
            <span className="small muted">Rank 1 costs {downloadBytes(1)} bytes · rank 2 costs {downloadBytes(2)} bytes</span>
          </label>
          <fieldset className="lm-design-field">
            <legend>Baseline rank</legend>
            <div className="segmented" role="group" aria-label="Baseline rank">
              {VALID_RANKS.map((r) => <button key={r} type="button" aria-pressed={baseline === r} onClick={() => setBaseline(r)}>Rank {r}</button>)}
            </div>
            <p className="small muted">Each example compares your rule with this fixed-rank baseline.</p>
          </fieldset>
        </div>
      </div>

      <div className="lm-design-explain">{explain}</div>

      <div className="lm-design-results" aria-live="polite">
        {results.map(({ preset, values, mine }) => {
          const v = verdict(mine);
          return (
            <article key={preset.id} className="card lm-design-result" data-tone={v.tone}>
              <h3>{preset.label}</h3>
              <p className="small muted">Singular values {sigma(values)}</p>
              <p className="lm-design-status"><strong>{v.text}</strong></p>
              <dl className="lm-design-metrics">
                <div><dt>Selected rank</dt><dd>{mine.rank ?? 'No rank selected'}</dd></div>
                <div><dt>Energy retained</dt><dd>{mine.energy === null ? '—' : pct(mine.energy)}</dd></div>
                <div><dt>Download per client</dt><dd>{mine.bytes ?? 0} bytes</dd></div>
              </dl>
              <ol className="lm-flo-bars lm-design-bars" aria-label="Components kept">
                {values.map((value, i) => {
                  const keep = mine.rank !== null && i < mine.rank;
                  return <li key={i} data-kept={keep}>
                    <span className="small">Component {i + 1}</span>
                    <span className="lm-flo-track"><span className="lm-flo-bar" style={{ width: `${(value / values[0]) * 100}%` }} /></span>
                    <span className="small lm-flo-tag">{keep ? 'Kept' : 'Discarded'}</span>
                  </li>;
                })}
              </ol>
              <p className="small lm-design-baseline">
                <span>Fixed-rank baseline</span>{' '}
                <span className="lm-design-nowrap">rank {baseline} · {downloadBytes(baseline)} bytes · {pct(retainedEnergy(values, baseline))} retained</span>
              </p>
            </article>
          );
        })}
      </div>
      <p className="lm-design-question">Which example needs a larger download to meet the same energy target?</p>

      <div className="card lm-work-card lm-design-preview">
        <div className="lm-design-preview-head">
          <h2>See the selected update</h2>
          <div className="segmented" role="group" aria-label="Preset to preview">
            {PRESETS.map((p) => <button key={p.id} type="button" aria-pressed={preview === p.id} onClick={() => setPreview(p.id)}>{p.label}</button>)}
          </div>
        </div>
        <h3>Clients upload to the server</h3>
        <div className="lm-work-clients">
          {basis.map((entries, i) => <section key={i} className="lm-work-client">
            <h3>Client {i + 1} · {i ? 100 - WEIGHT : WEIGHT}% weight</h3>
            <div className="lm-work-factors">
              <Matrix name={`B${i + 1}`} tone={i ? 'c2' : 'c1'} values={entries.map((entry) => [entry])} caption={<>B<sub>{i + 1}</sub> {entries.length}×1</>} />
              <Matrix name={`A${i + 1}`} tone={i ? 'c2' : 'c1'} values={[clientA[i]]} caption={<>A<sub>{i + 1}</sub> 1×{clientA[i].length}</>} />
            </div>
            <p className="small muted">Uploads A and B</p>
          </section>)}
        </div>
        <h3>Update produced by your rule · {shown.preset.label}</h3>
        {shown.mine.rank === null ? (
          <p className="lm-design-status"><strong>No rank selected,</strong> so the server sends nothing and there is no update to show.</p>
        ) : <>
          <div className="lm-work-factors lm-design-product">
            <Matrix name="Global B" values={B} row={row} />
            <span aria-hidden>×</span>
            <Matrix name="Global A" values={A} column={column} />
            <span aria-hidden>=</span>
            <div className="lm-design-output">
              <Matrix name={`Update from your rule (rank ${shown.mine.rank})`} values={output} row={row} column={column} onSelect={(i, j) => selectCell([i, j])} />
              <p className="small muted">Select a number in the update to see how it was calculated.</p>
            </div>
          </div>
          <p className="small" aria-live="polite">
            Cell ({row + 1}, {column + 1}) · {B[row].map((x, k) => `${fmt(x)} × ${fmt(A[k][column])}`).join(' + ')} = {fmt(output[row][column])}
          </p>
        </>}
      </div>

      <details className="card lm-dev lm-design-dev">
        <summary>Developer View <span className="lm-dev-tag">Python-style</span></summary>
        <div className="lm-dev-body">
          <p className="small muted">Read-only. How the selected rule picks a rank for each example, using the same settings as the cards above.</p>
          <CodeRows label="Current settings" rows={settings} />
          {results.map(({ preset, values, mine }) => <CodeRows key={preset.id} label={preset.label} rows={decision(values, mine)} />)}
        </div>
      </details>
    </section>
  );
}
