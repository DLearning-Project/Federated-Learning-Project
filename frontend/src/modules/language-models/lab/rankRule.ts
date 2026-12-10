/**
 * Presets and rank-rule logic for "Design a FLoRIST rank-selection rule". The presets are the page's
 * existing 2 × 2 examples; MatrixLab and the Developer View rule builder both use them.
 */
export const PRESETS = [
  { id: 'uneven', label: 'Uneven components', strength: 2 },
  { id: 'balanced', label: 'Balanced components', strength: 4 },
] as const;

export type PresetId = (typeof PRESETS)[number]['id'];

/** Layer size and precision of the synthetic example (see MatrixLab). */
export const LAYER = { rows: 2, cols: 2, bytesPerParam: 2 } as const;

/** Singular values of the preset's combined update for client-1 weight w (0–1). */
export function componentValues(w: number, strength: number): [number, number] {
  return [4 * w, strength * (1 - w)];
}

export const VALID_RANKS = Array.from({ length: Math.min(LAYER.rows, LAYER.cols) }, (_, i) => i + 1);

/**
 * Bytes each client downloads: the server sends back the global adapter at the chosen rank.
 * Same size formula as the calculator's upload_bytes: rank × (rows + cols) × bytes per parameter.
 */
export function downloadBytes(rank: number) {
  return rank * (LAYER.rows + LAYER.cols) * LAYER.bytesPerParam;
}

/** Share of the update's energy kept by the top `rank` components. */
export function retainedEnergy(values: readonly number[], rank: number) {
  const sq = [...values].map((v) => v * v).sort((a, b) => b - a);
  const total = sq.reduce((s, v) => s + v, 0);
  return total === 0 ? 1 : sq.slice(0, rank).reduce((s, v) => s + v, 0) / total;
}

export type RuleId = 'largest-fit' | 'smallest-target-fit';

export const RULES: { id: RuleId; label: string; description: string; code: string }[] = [
  {
    id: 'largest-fit',
    label: 'Max rank within budget',
    description: 'Choose the largest valid rank whose download fits the per-client budget. The energy target is not used.',
    code: 'rank = max(r for r in valid_ranks if download_bytes(r) <= budget_bytes)',
  },
  {
    id: 'smallest-target-fit',
    label: 'Min rank meeting energy target',
    description:
      'Among ranks whose download fits the budget, choose the smallest that keeps at least the energy target. If none reaches the target, fall back to the largest rank that fits.',
    code: 'fits = [r for r in valid_ranks if download_bytes(r) <= budget_bytes]\nrank = min((r for r in fits if energy(r) >= energy_target), default=max(fits))',
  },
];

export interface RuleInputs {
  rule: RuleId;
  budgetBytes: number;
  baselineRank: number;
  /** 0–1; used by the Min rank rule. */
  energyTarget: number;
}

export interface RankOutcome {
  rank: number | null;
  bytes: number | null;
  fits: boolean;
  energy: number | null;
  meetsTarget: boolean;
}

function outcome(rank: number | null, values: readonly number[], budget: number, target: number): RankOutcome {
  if (rank === null) return { rank, bytes: null, fits: false, energy: null, meetsTarget: false };
  const energy = retainedEnergy(values, rank);
  return { rank, bytes: downloadBytes(rank), fits: downloadBytes(rank) <= budget, energy, meetsTarget: energy >= target - 1e-12 };
}

export function applyRule(inputs: RuleInputs, values: readonly number[]) {
  const target = inputs.energyTarget;
  const fits = VALID_RANKS.filter((r) => downloadBytes(r) <= inputs.budgetBytes);
  let rank: number | null = null;
  if (fits.length) {
    if (inputs.rule === 'largest-fit') rank = Math.max(...fits);
    else rank = fits.find((r) => retainedEnergy(values, r) >= target - 1e-12) ?? Math.max(...fits);
  }
  return {
    rule: outcome(rank, values, inputs.budgetBytes, target),
    baseline: outcome(inputs.baselineRank, values, inputs.budgetBytes, target),
  };
}

/** Everything Design a FLoRIST rank-selection rule shows for one preset, from the same inputs. */
export interface RuleResult {
  /** Ranks whose download fits the budget. */
  affordable: number[];
  /** null when no rank fits the budget. */
  rank: number | null;
  /** Smallest-rank rule only: no affordable rank met the target, so it took the largest affordable rank. */
  fallback: boolean;
  energy: number | null;
  bytes: number | null;
  meetsTarget: boolean;
}

export function chooseRank(rule: RuleId, values: readonly number[], budgetBytes: number, energyTarget: number): RuleResult {
  const affordable = VALID_RANKS.filter((r) => downloadBytes(r) <= budgetBytes);
  if (!affordable.length) return { affordable, rank: null, fallback: false, energy: null, bytes: null, meetsTarget: false };
  const meeting = affordable.find((r) => retainedEnergy(values, r) >= energyTarget - 1e-12);
  const rank = rule === 'largest-fit' ? Math.max(...affordable) : meeting ?? Math.max(...affordable);
  const energy = retainedEnergy(values, rank);
  return { affordable, rank, fallback: rule === 'smallest-target-fit' && meeting === undefined, energy, bytes: downloadBytes(rank), meetsTarget: energy >= energyTarget - 1e-12 };
}
