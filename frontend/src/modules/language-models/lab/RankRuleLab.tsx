import { useId, useState } from 'react';

import { parseNumber } from '../../../components/NumberField';
import { applyRule, componentValues, downloadBytes, LAYER, PRESETS, RULES, VALID_RANKS, type RankOutcome, type RuleId, type RuleInputs } from './rankRule';

const BUDGET_LIMITS = { min: 0, max: 1_000_000, integer: true, label: 'budget_bytes' };
const TARGET_LIMITS = { min: 0.01, max: 1, label: 'energy_target' };

type Draft = { rule: RuleId; budget: string; baseline: number; target: string };
const toDraft = (r: RuleInputs): Draft => ({ rule: r.rule, budget: String(r.budgetBytes), baseline: r.baselineRank, target: String(r.energyTarget) });

const pct = (x: number) => `${Math.round(x * 100)}%`;

/**
 * Advanced Developer View on "Design a FLoRIST rank-selection rule": learners configure and test a
 * rank-selection rule. They pick one of the supported rules and set its inputs; nothing
 * they type is executed as code. Sizes are the global adapter each client downloads.
 */
export function RankRuleLab({ weight, target }: { weight: number; target: number }) {
  const id = useId();
  const [applied, setApplied] = useState<RuleInputs>(() => ({ rule: 'largest-fit', budgetBytes: 12, baselineRank: 2, energyTarget: target / 100 }));
  const [draft, setDraft] = useState<Draft>(() => toDraft(applied));
  const [errors, setErrors] = useState<string[]>([]);
  const dirty = JSON.stringify(draft) !== JSON.stringify(toDraft(applied));
  const w = weight / 100;
  const rule = RULES.find((r) => r.id === draft.rule)!;
  const usesTarget = draft.rule === 'smallest-target-fit';

  const run = () => {
    const [budget, budgetErr] = parseNumber(draft.budget, BUDGET_LIMITS);
    const [energyTarget, targetErr] = usesTarget ? parseNumber(draft.target, TARGET_LIMITS) : [applied.energyTarget, null];
    const found = [budgetErr, targetErr].filter((e): e is string => Boolean(e));
    setErrors(found);
    if (found.length) return;
    const next = { rule: draft.rule, budgetBytes: budget, baselineRank: draft.baseline, energyTarget };
    setApplied(next);
    setDraft(toDraft(next));
  };
  const reset = () => {
    setDraft(toDraft(applied));
    setErrors([]);
  };

  const appliedUsesTarget = applied.rule === 'smallest-target-fit';
  const rows = PRESETS.map((p) => {
    const values = componentValues(w, p.strength);
    return { preset: p, values, ...applyRule(applied, values) };
  });
  const appliedRule = RULES.find((r) => r.id === applied.rule)!;

  return (
    <section className="lm-rule" aria-labelledby={`${id}-title`}>
      <h3 id={`${id}-title`}>Configure and test a rank-selection rule</h3>
      <p className="lm-dev-bloom">Advanced · Evaluate and Create</p>
      <ol className="lm-dev-steps small">
        <li>Choose a rule.</li>
        <li>Set your per-client download budget, and your energy target if the rule uses one.</li>
        <li>Run it on both presets and compare it with the fixed-rank baseline.</li>
        <li>Explain where your configuration succeeds or fails, and why.</li>
      </ol>

      <div className="lm-rule-code">
        <p className="lm-dev-label">Fixed for this example · read-only</p>
        <pre>
          <code>
            {`# one ${LAYER.rows} × ${LAYER.cols} layer
rows, cols = ${LAYER.rows}, ${LAYER.cols}
bytes_per_param = ${LAYER.bytesPerParam}
valid_ranks = [${VALID_RANKS.join(', ')}]
# the server sends each client the global adapter at the chosen rank
download_bytes = lambda r: r * (rows + cols) * bytes_per_param`}
          </code>
        </pre>

        <div className="lm-dev-head">
          <p className="lm-dev-label">Editable inputs</p>
          {dirty && (
            <span className="lm-dev-dirty" role="status">
              Unapplied changes
            </span>
          )}
        </div>
        <div className="lm-rule-inputs">
          <label className="lm-rule-field lm-rule-wide">
            <span>Rule</span>
            <select className="select" value={draft.rule} aria-describedby={`${id}-desc`} onChange={(e) => setDraft({ ...draft, rule: e.target.value as RuleId })}>
              {RULES.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.label}
                </option>
              ))}
            </select>
          </label>
          <p id={`${id}-desc`} className="small lm-rule-desc">
            {rule.description}
          </p>
          <label className="lm-rule-field">
            <code>budget_bytes =</code>
            <input
              className="input"
              inputMode="numeric"
              value={draft.budget}
              aria-invalid={errors.some((e) => e.startsWith('budget_bytes'))}
              onChange={(e) => setDraft({ ...draft, budget: e.target.value })}
              onKeyDown={(e) => e.key === 'Enter' && run()}
            />
          </label>
          {usesTarget && (
            <label className="lm-rule-field">
              <code>energy_target =</code>
              <input
                className="input"
                inputMode="decimal"
                value={draft.target}
                aria-invalid={errors.some((e) => e.startsWith('energy_target'))}
                onChange={(e) => setDraft({ ...draft, target: e.target.value })}
                onKeyDown={(e) => e.key === 'Enter' && run()}
              />
            </label>
          )}
          <label className="lm-rule-field">
            <code>baseline_rank =</code>
            <select className="select" value={draft.baseline} onChange={(e) => setDraft({ ...draft, baseline: Number(e.target.value) })}>
              {VALID_RANKS.map((r) => (
                <option key={r} value={r}>
                  {r}
                </option>
              ))}
            </select>
          </label>
        </div>
        <pre aria-label="Selected rule expression">
          <code>{rule.code}</code>
        </pre>
        {errors.length > 0 && (
          <div className="lm-dev-errors" role="alert">
            <strong>Not run. The last results are still shown.</strong>
            <ul>
              {errors.map((e) => (
                <li key={e}>{e}</li>
              ))}
            </ul>
          </div>
        )}
        <div className="btn-row">
          <button type="button" className="btn btn-primary" onClick={run}>
            Run on both presets
          </button>
          <button type="button" className="btn btn-secondary" onClick={reset} disabled={!dirty && errors.length === 0}>
            Reset code
          </button>
        </div>
      </div>

      <p className="small muted" aria-live="polite">
        Last run: {appliedRule.label} · download budget {applied.budgetBytes} bytes per client
        {appliedUsesTarget && ` · energy target ${pct(applied.energyTarget)}`} · baseline rank {applied.baselineRank} · client 1 weight {weight}%.
      </p>
      {rows.map(({ preset, values, rule: mine, baseline }) => (
        <article key={preset.id} className="lm-rule-preset">
          <h4>
            {preset.label} <span className="small muted">· singular values {values.map((v) => Number(v.toFixed(3))).join(', ')}</span>
          </h4>
          <dl className="lm-rule-grid">
            <Outcome title="Your rule" o={mine} budget={applied.budgetBytes} showTarget={appliedUsesTarget} />
            <Outcome title={`Baseline · rank ${applied.baselineRank}`} o={baseline} budget={applied.budgetBytes} showTarget={appliedUsesTarget} />
          </dl>
          <p className="small">{verdict(mine, baseline)}</p>
        </article>
      ))}

      <label className="lm-rule-explain">
        <span>Explain where your configuration succeeds or fails on each preset (not saved)</span>
        <textarea className="input" rows={3} />
      </label>
    </section>
  );
}

function Outcome({ title, o, budget, showTarget }: { title: string; o: RankOutcome; budget: number; showTarget: boolean }) {
  if (o.rank === null) {
    return (
      <div className="lm-rule-out" data-fits="false">
        <dt>{title}</dt>
        <dd>
          <strong>No valid rank fits.</strong> A rank-1 download is {downloadBytes(1)} bytes, more than the {budget}-byte budget. Nothing can be sent.
        </dd>
      </div>
    );
  }
  return (
    <div className="lm-rule-out" data-fits={o.fits}>
      <dt>{title}</dt>
      <dd>
        <span>
          Rank <strong>{o.rank}</strong>
        </span>
        <span>
          B {LAYER.rows} × {o.rank} · A {o.rank} × {LAYER.cols}
        </span>
        <span>Download per client: {o.bytes} bytes</span>
        <span>{o.fits ? 'Within the download budget' : 'Over the download budget'}</span>
        <span>
          Keeps {pct(o.energy!)} of the energy{showTarget && !o.meetsTarget ? ' · below target' : ''}
        </span>
      </dd>
    </div>
  );
}

function verdict(mine: RankOutcome, base: RankOutcome) {
  if (mine.rank === null) return base.fits ? 'Your rule finds no rank to download, while the baseline fits.' : 'Neither choice fits this download budget.';
  if (mine.rank === base.rank) return 'Same choice as the baseline on this preset.';
  const bytes = mine.bytes! - base.bytes!;
  const energy = Math.round((mine.energy! - base.energy!) * 100);
  const sends = bytes < 0 ? `downloads ${-bytes} fewer bytes per client` : `downloads ${bytes} more bytes per client`;
  const keeps = energy === 0 ? 'keeps the same energy' : energy > 0 ? `keeps ${energy} points more energy` : `keeps ${-energy} points less energy`;
  const budget = base.fits === mine.fits ? '' : mine.fits ? ' It fits the download budget; the baseline does not.' : ' The baseline fits the download budget; your rule does not.';
  return `Your rule ${sends} and ${keeps} than the baseline.${budget}`;
}
