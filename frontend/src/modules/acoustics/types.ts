import type { CalcEnvelope } from '../../services/api';

/** Mirrors backend/app/modules/acoustics/schemas.py — keep field names in sync. */
export interface ClientUpdate {
  name: string;
  sample_count: number;
  vector: number[];
}

export interface FedAvgInput {
  clients: ClientUpdate[];
}

export interface ClientWeight {
  name: string;
  sample_count: number;
  weight: number;
}

export interface FedAvgResult {
  total_samples: number;
  weights: ClientWeight[];
  global_vector: number[];
  unweighted_mean: number[];
}

export type FedAvgResponse = CalcEnvelope<FedAvgInput, FedAvgResult>;

export type SampleRate = 16000 | 32000;
export type FftSize = 256 | 512 | 1024 | 2048 | 4096;

/** The front-end settings the presets and Advanced controls change. */
export interface SpectrogramSettings {
  sample_rate_hz: SampleRate;
  n_fft: FftSize;
  hop_length: number;
  n_mels: number;
  fmin_hz: number;
  fmax_hz: number;
}

export interface SpectrogramInput extends SpectrogramSettings {
  source: 'synthetic' | 'recording';
  clip_id: string | null;
}

export interface StageTimings {
  read_ms: number;
  resample_ms: number;
  stft_ms: number;
  mel_ms: number;
  total_ms: number;
}

export interface SpectrogramResult {
  source_label: string;
  recording_id: string | null;
  original_sample_rate_hz: number;
  clip_seconds: number;
  rms_dbfs: number;
  frames: number;
  mel_bins: number;
  frame_seconds: number;
  empty_mel_filters: number;
  db_max: number;
  db_min_shown: number;
  mel_center_hz: number[];
  spectrogram_db: number[][]; // [mel bin, low to high frequency][frame]
  /** Typical lake background per Mel band (display only); null for the synthetic signal. */
  background_db?: number[] | null;
  background_clips?: number;
  timings: StageTimings;
}

export type SpectrogramResponse = CalcEnvelope<SpectrogramInput, SpectrogramResult>;

export type ClipCategory = 'speedboat_target' | 'speedboat_other' | 'noise' | 'test_vessel' | 'test_noise';

export interface ClipInfo {
  id: string;
  label: string;
  category: ClipCategory;
  recording_id: string;
  /** Curated test-set clips only (curate_web_clips.py). */
  group?: string | null;
  note?: string | null;
  closest_distance?: string | null;
  scores?: { run: string; score: number }[] | null;
}

export interface ClipList {
  dataset_found: boolean;
  folder_hint: string;
  clips: ClipInfo[];
  /** 'sample': the small sample folder; 'test': curated windows from the test split. */
  clip_set?: 'sample' | 'test';
  runs?: { id: string; label: string; threshold: number }[];
}

export interface ClientRow {
  name: string;
  samples: string;
  vector: string[];
}

export type Scenario = 'balanced' | 'skewed';

/* ---------- Measured training results (GET /acoustics/experiments) ----------
 * Mirrors training/acoustics/export_web.py. Every number is from a saved run record. */

export interface WindowMetrics {
  accuracy: number;
  balanced_accuracy: number;
  precision_vessel: number;
  recall_vessel: number;
  f1_vessel: number;
  precision_no_vessel: number;
  recall_no_vessel: number;
  f1_no_vessel: number;
  macro_f1: number;
  roc_auc: number;
  threshold: number;
  n: number;
  confusion: { tn: number; fp: number; fn: number; tp: number };
}

export interface CurvePoint {
  step: number;
  passes: number;
  stage: 'head' | 'all';
  train_loss: number;
  val_loss: number;
  val_roc_auc: number;
  val_balanced_accuracy_at_0_5: number;
  seconds: number;
  client_train_loss?: number[];
  client_val_roc_auc?: number[] | null;
  bytes_cumulative?: number;
}

export interface RecallRow {
  group: string;
  windows: number;
  recall: number;
}

export interface Experiment {
  id: string;
  label: string;
  method: 'centralized' | 'fedavg';
  partition: 'iid' | 'day' | null;
  local_epochs: number | null;
  run_id: string;
  clients: number;
  step_unit: 'epoch' | 'round';
  curve: CurvePoint[];
  selected: { step: number; passes: number; val_roc_auc: number };
  val: WindowMetrics;
  val_scoring: string;
  test: WindowMetrics | null;
  test_breakdown: {
    threshold: number;
    vessel_recall_by_distance: RecallRow[];
    vessel_recall_by_source: RecallRow[];
    background_windows: number;
    note: string;
  } | null;
  training: {
    steps: number;
    passes_over_training_data: number;
    median_seconds_per_step: number;
    seconds_total_recorded: number;
    seconds_note: string | null;
    peak_vram_mb: number;
    lr: number;
    label_smoothing: number;
    batch_size: number;
    early_stopping: unknown;
    optimizer: string;
  };
  federated: {
    client_sample_counts: number[];
    aggregation_weights: number[];
    head_rounds: number;
    rounds_all_layers: number;
    total_rounds: number;
    local_epochs: number;
    bytes_total: number;
    model_state_bytes: number;
    optimizer_reset: string;
    participation: string;
  } | null;
  code: { commit: string | null; dirty: boolean | null };
  reproduce: string | null;
}

export interface PartitionClient {
  client: string;
  windows: number;
  vessel: number;
  no_vessel: number;
  vessel_share: number;
  recording_days: Record<string, number>;
  ship_sessions: number;
  background_files: number;
  sources_top: Record<string, number>;
  /** Every sound source with its vessel-window count (export_web.py). */
  sources_all?: Record<string, number>;
  multiple_sources_share: number;
  closest_distance: Record<string, number>;
}

export interface ModelSummary {
  name: string;
  input: string;
  front_end: Record<string, number>;
  backbone_blocks: { name: string; type: string; parameters: number }[];
  head: { name: string; type: string; parameters: number }[];
  total_parameters: number;
  state_dict_bytes: number;
  output_shape: number[];
}

export interface ExperimentsResult {
  generated_at: string;
  source: string;
  task: string;
  dataset: { name: string; split_counts: Record<'train' | 'val' | 'test', { windows: number; vessel: number; no_vessel: number }>; grouping: string };
  experiments: Experiment[];
  partitions: { iid: PartitionClient[]; day: PartitionClient[] };
  partition_rule: string;
  model: ModelSummary;
  selection_rule: string;
  limitations: string[];
}

export type ExperimentsResponse = CalcEnvelope<{ source_file: string }, ExperimentsResult>;

export type LearningLevel = 'beginner' | 'intermediate' | 'advanced';
