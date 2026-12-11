import { parseNumber } from '../../../components/NumberField';
import type { LoraCalcInput, LoraForm } from '../types';

/**
 * Settings for "Explore communication costs". Shared by the Settings form and the
 * Developer View so both use exactly the same defaults and validation.
 */
export const DEFAULT_FORM: LoraForm = {
  d_in: '1024',
  d_out: '1024',
  rank: '64',
  clients: '10',
  rounds: '50',
  bytes_per_param: '2',
};

export const LIMITS = {
  d_in: { min: 1, max: 16384, label: 'Input dimension' },
  d_out: { min: 1, max: 16384, label: 'Output dimension' },
  rank: { min: 1, max: 16384, label: 'LoRA rank' },
  clients: { min: 1, max: 1000, label: 'Clients' },
  rounds: { min: 1, max: 1000, label: 'Rounds' },
} as const;

/** The options offered by the Settings form's bytes-per-parameter select. */
export const BYTES_OPTIONS = ['1', '2', '4'] as const;

type NumericKey = keyof typeof LIMITS;
export type FormErrors = Partial<Record<keyof LoraForm, string>>;

export function parseForm(form: LoraForm): {
  input: LoraCalcInput | null;
  errors: FormErrors;
} {
  const errors: FormErrors = {};
  const values: Partial<Record<NumericKey, number>> = {};
  for (const key of Object.keys(LIMITS) as NumericKey[]) {
    const [n, err] = parseNumber(form[key], { ...LIMITS[key], integer: true });
    if (err) errors[key] = err;
    else values[key] = n;
  }
  if (!(BYTES_OPTIONS as readonly string[]).includes(form.bytes_per_param)) errors.bytes_per_param = 'Bytes per parameter must be 1, 2 or 4.';
  // Same rule the backend enforces (schemas.py rank_within_dims).
  if (!errors.rank && values.d_in !== undefined && values.d_out !== undefined) {
    const limit = Math.min(values.d_in, values.d_out);
    if (values.rank! > limit) errors.rank = `LoRA rank must be at most the smaller dimension (${limit}).`;
  }
  if (Object.keys(errors).length) return { input: null, errors };
  return {
    input: {
      d_in: values.d_in!,
      d_out: values.d_out!,
      rank: values.rank!,
      clients: values.clients!,
      rounds: values.rounds!,
      bytes_per_param: Number(form.bytes_per_param) as 1 | 2 | 4,
    },
    errors,
  };
}

export function sameInputs(a: LoraCalcInput, b: LoraCalcInput) {
  return (Object.keys(a) as (keyof LoraCalcInput)[]).every((k) => a[k] === b[k]);
}
