/**
 * Update-tensor shapes. A client's update is a list of layer tensors; the server stacks the
 * updates of the participating clients into U with shape [clients × parameters] and
 * aggregates with weights n_k / N (FedAvg): w = Σ_k (n_k / N) · u_k, which has shape [1 × parameters].
 * Shapes here are illustrative models of real network sizes.
 */
export type Precision = 'fp32' | 'fp16' | 'int8';
export const PRECISIONS: Precision[] = ['fp32', 'fp16', 'int8'];
export const BYTES: Record<Precision, number> = { fp32: 4, fp16: 2, int8: 1 };
export const KEEP_OPTIONS = [1, 0.5, 0.1];

export interface Layer {
  name: string;
  shape: number[];
  /** How many identical layers of this shape the model has. */
  count: number;
}

export interface ModelSpec {
  id: string;
  label: string;
  blurb: string;
  layers: Layer[];
  /** Seconds per local epoch on an RTX Desktop (illustrative). */
  epochSecRtx: number;
  /** Memory needed to train, in GB (illustrative). */
  trainMemGb: number;
}

export const MODELS: ModelSpec[] = [
  {
    id: 'cnn-small',
    label: 'Small CNN',
    blurb: 'A compact image classifier. Cheap to send, quick to train.',
    layers: [
      { name: 'conv1', shape: [32, 3, 3, 3], count: 1 },
      { name: 'conv2', shape: [64, 32, 3, 3], count: 1 },
      { name: 'conv3', shape: [128, 64, 3, 3], count: 1 },
      { name: 'fc1', shape: [256, 2048], count: 1 },
      { name: 'fc2', shape: [10, 256], count: 1 },
    ],
    epochSecRtx: 3,
    trainMemGb: 1,
  },
  {
    id: 'cnn-mobile',
    label: 'MobileNet-scale CNN',
    blurb: 'About the size of the CNN in the acoustics pathway.',
    layers: [
      { name: 'stem', shape: [32, 3, 3, 3], count: 1 },
      { name: 'block1', shape: [96, 32, 3, 3], count: 1 },
      { name: 'block2', shape: [320, 96, 3, 3], count: 1 },
      { name: 'block3', shape: [960, 320, 3, 3], count: 1 },
      { name: 'head', shape: [200, 960], count: 1 },
    ],
    epochSecRtx: 12,
    trainMemGb: 3,
  },
  {
    id: 'lora',
    label: 'LoRA adapters (rank 8)',
    blurb: 'Only the small A and B matrices of a 32-layer, 4096-wide model are sent. The LoRA pathway explains how they are combined.',
    layers: [
      { name: 'q_proj.A', shape: [8, 4096], count: 32 },
      { name: 'q_proj.B', shape: [4096, 8], count: 32 },
      { name: 'v_proj.A', shape: [8, 4096], count: 32 },
      { name: 'v_proj.B', shape: [4096, 8], count: 32 },
    ],
    epochSecRtx: 25,
    trainMemGb: 6,
  },
];

export const modelById = (id: string): ModelSpec => MODELS.find((m) => m.id === id) ?? MODELS[0];

export const layerParams = (l: Layer): number => l.shape.reduce((a, b) => a * b, 1) * l.count;
export const modelParams = (m: ModelSpec): number => m.layers.reduce((s, l) => s + layerParams(l), 0);

export interface Compression {
  precision: Precision;
  /** Fraction of values kept (top-k sparsification); 1 means send everything. */
  keep: number;
}

/** Values sent per update after sparsification. */
export const sentValues = (params: number, c: Compression): number => Math.round(params * c.keep);

/** Bytes for `params` values: each value at the chosen precision, plus a 4-byte index when sparse. */
export function bytesFor(params: number, c: Compression): number {
  const k = sentValues(params, c);
  return k * BYTES[c.precision] + (c.keep < 1 ? k * 4 : 0);
}

export const updateBytes = (m: ModelSpec, c: Compression): number => bytesFor(modelParams(m), c);

/** Shape of the stacked update matrix U for `participants` clients. */
export const stackShape = (participants: number, m: ModelSpec, c: Compression): [number, number] => [participants, sentValues(modelParams(m), c)];

/** FedAvg weights n_k / N over the participating clients. */
export function aggregationWeights(nks: number[]): number[] {
  const total = nks.reduce((a, b) => a + b, 0);
  return nks.map((n) => (total ? n / total : 0));
}

export const shapeText = (l: Layer): string => l.shape.join('×') + (l.count > 1 ? ` (×${l.count})` : '');

export function fmtCount(n: number): string {
  if (n >= 1e6) return `${(n / 1e6).toFixed(n >= 1e7 ? 0 : 1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(n >= 1e4 ? 0 : 1)}k`;
  return String(n);
}

export function fmtBytes(b: number): string {
  if (b >= 1e6) return `${(b / 1e6).toFixed(b >= 1e7 ? 1 : 2)} MB`;
  if (b >= 1e3) return `${(b / 1e3).toFixed(0)} kB`;
  return `${b} B`;
}
