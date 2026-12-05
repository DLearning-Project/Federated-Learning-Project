import { useEffect } from 'react';
import { useApiAction } from '../../../hooks/useApiAction';
import { getExperiments } from '../api';
import type { Experiment } from '../types';

/** Loads the measured results once per session (shared across levels). */
export function useExperiments() {
  const action = useApiAction('ac.experiments', getExperiments);
  const { state, run } = action;
  useEffect(() => {
    if (state.status === 'idle') void run(undefined);
  }, [state.status, run]);
  return action;
}

/** Color follows the method (validated palette); line style follows local epochs. */
export const METHOD_COLOR: Record<string, string> = {
  centralized: 'var(--ac-series-central)',
  iid: 'var(--ac-series-iid)',
  day: 'var(--ac-series-day)',
};

export const STATION_COLOR = ['var(--ac-station-a)', 'var(--ac-station-b)', 'var(--ac-station-c)'];

export function colorOf(e: Experiment): string {
  return METHOD_COLOR[e.partition ?? 'centralized'];
}

export function shortLabel(e: Experiment): string {
  if (e.method === 'centralized') return 'Centralized';
  return `FedAvg ${e.partition === 'iid' ? 'IID' : 'by day'} · E=${e.local_epochs}`;
}

export const pct = (v: number | null | undefined, digits = 1) => (v === null || v === undefined || Number.isNaN(v) ? '–' : `${(v * 100).toFixed(digits)}%`);
export const mib = (bytes: number) => `${(bytes / 2 ** 20).toFixed(0)} MiB`;

export const PARTITION_LABEL = { iid: 'IID (random)', day: 'By recording day (non-IID)' } as const;
