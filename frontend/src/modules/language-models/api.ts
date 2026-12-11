import { API_BASE_URL, API_PREFIX, apiGet, apiPost } from '../../services/api';
import type { GlossaryTerm, LoraCalcInput, LoraCalcResponse, PaperResponse, SimulatorRoundInput, SimulatorRoundResponse } from './types';

export function calculateLora(input: LoraCalcInput, signal?: AbortSignal) {
  return apiPost<LoraCalcResponse>('/language-models/calculate', input, signal);
}

export function simulateRound(input: SimulatorRoundInput, signal?: AbortSignal) {
  return apiPost<SimulatorRoundResponse>('/language-models/simulator/round', input, signal);
}

export function fetchGlossary(signal?: AbortSignal) {
  return apiGet<GlossaryTerm[]>('/language-models/glossary', signal);
}

export function fetchPaper(signal?: AbortSignal) {
  return apiGet<PaperResponse>('/language-models/paper', signal);
}

/* ---------- Ask the LoRA tutor ---------- */

export interface TutorTurn {
  role: 'user' | 'assistant';
  content: string;
}

export interface TutorContextPayload {
  page: 1 | 2 | 3;
  level: 'beginner' | 'student' | 'researcher';
  learn?: Record<'d_in' | 'd_out' | 'rank' | 'clients' | 'rounds' | 'bytes_per_param', number>;
  compare?: { method: 'FedIT' | 'FLoRA' | 'FFA-LoRA' | 'FLoRIST'; weight: number; target: number };
  design?: { rule: 'smallest-target-fit' | 'largest-fit'; target: number; budget: number; baseline: 1 | 2; preview: 'uneven' | 'balanced' };
}

export interface TutorReply {
  reply: string;
  scope: 'answered' | 'out_of_scope';
}

export type TutorErrorKind = 'unavailable' | 'rate_limited' | 'timeout' | 'network' | 'server';

export class TutorRequestError extends Error {
  constructor(public kind: TutorErrorKind, message: string) {
    super(message);
    this.name = 'TutorRequestError';
  }
}

/** The tutor waits longer than other calls (the model can take a few seconds), so it has its own fetch. */
const TUTOR_TIMEOUT_MS = 30_000;

export async function askTutor(body: { message: string; history: TutorTurn[]; context: TutorContextPayload }, signal?: AbortSignal): Promise<TutorReply> {
  const timeout = new AbortController();
  const timer = window.setTimeout(() => timeout.abort(), TUTOR_TIMEOUT_MS);
  const onAbort = () => timeout.abort();
  signal?.addEventListener('abort', onAbort, { once: true });
  let res: Response;
  try {
    res = await fetch(`${API_BASE_URL}${API_PREFIX}/language-models/tutor`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: timeout.signal,
    });
  } catch (err) {
    if (signal?.aborted) throw err;
    if (timeout.signal.aborted) throw new TutorRequestError('timeout', 'The tutor took too long to answer.');
    throw new TutorRequestError('network', 'The tutor cannot reach the server right now.');
  } finally {
    window.clearTimeout(timer);
    signal?.removeEventListener('abort', onAbort);
  }
  if (res.ok) return (await res.json()) as TutorReply;
  let detail = '';
  try {
    const data = await res.json();
    if (typeof data.detail === 'string') detail = data.detail;
  } catch {
    /* non-JSON body */
  }
  if (res.status === 503) throw new TutorRequestError('unavailable', detail || 'The tutor is unavailable right now.');
  if (res.status === 429) throw new TutorRequestError('rate_limited', detail || 'Too many questions in a short time. Wait a minute, then try again.');
  if (res.status === 504) throw new TutorRequestError('timeout', detail || 'The tutor took too long to answer.');
  if (res.status === 422) throw new TutorRequestError('server', 'That message could not be sent. Keep it under 600 characters.');
  throw new TutorRequestError('server', detail || 'The tutor could not answer.');
}
