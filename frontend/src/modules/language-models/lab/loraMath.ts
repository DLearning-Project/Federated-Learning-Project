import type { LoraCalcInput, LoraCalcResult } from '../types';

export type LoraLayerCounts = Pick<
  LoraCalcResult,
  'full_params' | 'adapter_params' | 'a_params' | 'b_params' | 'savings_ratio' | 'per_client_update_bytes' | 'full_update_bytes'
>;

/**
 * Per-layer parameter and byte counts for one adapted weight matrix.
 * Same formulas as `calculate()` in backend/app/modules/language_models/service.py (the
 * communication calculator), so animations that must render without the backend show the
 * calculator's numbers. Keep the two in sync.
 */
export function loraLayerCounts({ d_in, d_out, rank, bytes_per_param }: Pick<LoraCalcInput, 'd_in' | 'd_out' | 'rank' | 'bytes_per_param'>): LoraLayerCounts {
  const full = d_in * d_out;
  const a_params = rank * d_in;
  const b_params = d_out * rank;
  const adapter = a_params + b_params;
  return {
    full_params: full,
    adapter_params: adapter,
    a_params,
    b_params,
    savings_ratio: full / adapter,
    per_client_update_bytes: adapter * bytes_per_param,
    full_update_bytes: full * bytes_per_param,
  };
}
