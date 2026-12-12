import type { DeviceClass } from './devices';
import type { Precision } from './matrix';

/**
 * Task, non-IID and accuracy helpers, ported from the FL-DigiTwin dashboard (datasets.js):
 * dataset specs, the Dirichlet partition, and the accuracy curve. The accuracy numbers are
 * simulation parameters, not results of real training.
 */
export type DatasetId = 'svhn' | 'cifar10' | 'mnist';
export const DATASET_IDS: DatasetId[] = ['svhn', 'cifar10', 'mnist'];
export const DEFAULT_DATASET: DatasetId = 'svhn';
export const DEFAULT_ALPHA = 100;

export interface DatasetSpec {
  id: DatasetId;
  label: string;
  full: string;
  classes: string[];
  train: number;
  /** Accuracy curve (%): starting point, asymptote, and time constant in effective rounds. */
  acc: { floor: number; ceil: number; tau: number };
}

const DIGITS = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'];
const CIFAR = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck'];

export const DATASETS: Record<DatasetId, DatasetSpec> = {
  svhn: { id: 'svhn', label: 'SVHN', full: 'Street View House Numbers', classes: DIGITS, train: 73257, acc: { floor: 72, ceil: 98, tau: 38 } },
  cifar10: { id: 'cifar10', label: 'CIFAR-10', full: 'Everyday object photos', classes: CIFAR, train: 50000, acc: { floor: 70, ceil: 90, tau: 55 } },
  mnist: { id: 'mnist', label: 'MNIST', full: 'Handwritten digits', classes: DIGITS, train: 60000, acc: { floor: 80, ceil: 99.4, tau: 22 } },
};

export const ALPHAS: { value: number; label: string }[] = [
  { value: 0.1, label: 'Extreme non-IID (α = 0.1)' },
  { value: 0.5, label: 'Strong non-IID (α = 0.5)' },
  { value: 1, label: 'Mild non-IID (α = 1)' },
  { value: 100, label: 'IID, evenly mixed (α = 100)' },
];

export const TARGETS = [80, 85, 90];

/** Non-IID data lowers the accuracy ceiling and slows convergence (same rule as the dashboard). */
export function accuracyParams(id: DatasetId, alpha: number) {
  const { acc } = DATASETS[id];
  const a = Number.isFinite(alpha) && alpha > 0 ? alpha : DEFAULT_ALPHA;
  return { floor: acc.floor, ceil: acc.ceil - 0.6 / (a + 0.2), tau: acc.tau * Math.min(2.5, 1 + 0.15 / a) };
}

export type AccuracyParams = ReturnType<typeof accuracyParams>;

export const accuracyAfter = (p: AccuracyParams, effectiveRounds: number): number => p.floor + (p.ceil - p.floor) * (1 - Math.exp(-Math.max(0, effectiveRounds) / p.tau));

/** Effective rounds needed to reach `target` %, or null when the target is at or above the ceiling. */
export function effectiveRoundsFor(p: AccuracyParams, target: number): number | null {
  if (target >= p.ceil - 1e-9) return null;
  if (target <= p.floor) return 0;
  return -p.tau * Math.log(1 - (target - p.floor) / (p.ceil - p.floor));
}

/* ----- progress per round: how much one round moves the global model (assumptions) ----- */

/** Local epochs help with diminishing returns. Equal to 1 at the default of 3 epochs. */
export const epochProgress = (epochs: number): number => (1 - Math.exp(-epochs / 2)) / (1 - Math.exp(-1.5));

/** Compressing the update costs a little progress per round. */
export function compressionProgress(precision: Precision, keep: number): number {
  const p = precision === 'fp32' ? 1 : precision === 'fp16' ? 0.99 : 0.96;
  const k = keep >= 1 ? 1 : keep >= 0.5 ? 0.97 : 0.85;
  return p * k;
}

/* ----- deterministic Dirichlet partition (same method as the dashboard) ----- */

function hash(str: string): number {
  let h = 1779033703 ^ str.length;
  for (let i = 0; i < str.length; i++) {
    h = Math.imul(h ^ str.charCodeAt(i), 3432918353);
    h = (h << 13) | (h >>> 19);
  }
  return (Math.imul(h ^ (h >>> 16), 2246822507) ^ Math.imul(h ^ (h >>> 13), 3266489909)) >>> 0;
}

function rngFrom(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function normal(rng: () => number): number {
  const u = Math.max(rng(), 1e-12);
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}

function gamma(rng: () => number, a: number): number {
  if (a < 1) return gamma(rng, a + 1) * Math.pow(Math.max(rng(), 1e-12), 1 / a);
  const d = a - 1 / 3;
  const c = 1 / Math.sqrt(9 * d);
  for (let i = 0; i < 100; i++) {
    const x = normal(rng);
    const v = Math.pow(1 + c * x, 3);
    if (v <= 0) continue;
    const u = rng();
    if (Math.log(Math.max(u, 1e-12)) < 0.5 * x * x + d - d * v + d * Math.log(v)) return d * v;
  }
  return d;
}

function dirichlet(rng: () => number, k: number, alpha: number): number[] {
  const g = Array.from({ length: k }, () => gamma(rng, alpha) + 1e-12);
  const s = g.reduce((x, y) => x + y, 0);
  return s > 0 && Number.isFinite(s) ? g.map((x) => x / s) : Array(k).fill(1 / k);
}

function largestRemainder(p: number[], total: number): number[] {
  const raw = p.map((x) => x * total);
  const out = raw.map(Math.floor);
  let left = total - out.reduce((a, b) => a + b, 0);
  raw
    .map((x, i) => [x - Math.floor(x), i] as const)
    .sort((a, b) => b[0] - a[0])
    .forEach(([, i]) => {
      if (left-- > 0) out[i]++;
    });
  return out;
}

/** Faster hardware holds more samples (same weights as the dashboard). */
const SAMPLE_WEIGHT: Record<DeviceClass, number> = { rtx: 2, agx: 1, nano: 0.5 };

export interface ClientData {
  samples: number;
  /** Samples per class. */
  counts: number[];
  /** Class mix (sums to 1). */
  p: number[];
  /** 0 = every class equally likely, 1 = a single class. */
  skew: number;
}

export function skewWord(skew: number): string {
  return skew < 0.15 ? 'evenly mixed' : skew < 0.4 ? 'mildly skewed' : skew < 0.7 ? 'strongly skewed' : 'extremely skewed';
}

/** Splits the dataset across clients: sizes follow hardware, class mixes are drawn from Dirichlet(α). */
export function partitionData(id: DatasetId, alpha: number, clients: { id: string; cls: DeviceClass }[]): { rows: ClientData[]; meanSkew: number } {
  const spec = DATASETS[id];
  const k = spec.classes.length;
  const a = Number.isFinite(alpha) && alpha > 0 ? alpha : DEFAULT_ALPHA;
  const totalW = clients.reduce((s, c) => s + SAMPLE_WEIGHT[c.cls], 0) || 1;
  const sizes = largestRemainder(clients.map((c) => SAMPLE_WEIGHT[c.cls] / totalW), clients.length ? spec.train : 0);
  const rows = clients.map((c, i) => {
    const p = dirichlet(rngFrom(hash(`${spec.id}|${a}|${c.id}|${k}`)), k, a);
    const counts = largestRemainder(p, sizes[i]);
    const skew = k > 1 ? (0.5 * p.reduce((x, y) => x + Math.abs(y - 1 / k), 0)) / (1 - 1 / k) : 0;
    return { samples: sizes[i], counts, p, skew };
  });
  return { rows, meanSkew: rows.length ? rows.reduce((s, r) => s + r.skew, 0) / rows.length : 0 };
}
