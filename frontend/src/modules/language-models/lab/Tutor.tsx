import { useEffect, useId, useRef, useState, type FormEvent, type KeyboardEvent } from 'react';

import { useModuleState } from '../../../app/AppStateContext';
import { askTutor, TutorRequestError, type TutorContextPayload, type TutorErrorKind, type TutorTurn } from '../api';
import type { LoraForm } from '../types';
import { DEFAULT_FORM, parseForm } from './calcForm';
import { useLab } from './LabContext';
import { useTutorLive } from './tutorContext';

/**
 * Ask the LoRA tutor: a launcher in the bottom-right corner of every Language Models tab and a
 * chat panel (a bottom sheet on phones). The conversation is module state, so it survives closing
 * the panel and switching tabs; a page refresh clears it. Scope, limits and the API key live on
 * the server (backend/app/modules/language_models/tutor.py).
 */

const MAX_MESSAGE = 600;
const MAX_TURNS_SENT = 16;
const STARTERS: Record<1 | 2 | 3, string> = {
  1: 'How does rank affect upload size?',
  2: 'How does the selected method combine A and B?',
  3: 'Why did this example select that rank?',
};

type Status = { kind: 'idle' } | { kind: 'loading' } | { kind: 'error'; error: TutorErrorKind; message: string; retry: string };

export function Tutor() {
  const { page, level } = useLab();
  const [form] = useModuleState<LoraForm>('lm.form', DEFAULT_FORM);
  const [live] = useTutorLive();
  const [open, setOpen] = useModuleState('lm.tutor.open', false);
  const [messages, setMessages] = useModuleState<TutorTurn[]>('lm.tutor.messages', []);
  const [draft, setDraft] = useModuleState('lm.tutor.draft', '');
  const [status, setStatus] = useState<Status>({ kind: 'idle' });
  const launcherRef = useRef<HTMLButtonElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const logRef = useRef<HTMLOListElement>(null);
  const abortRef = useRef<AbortController | null>(null);
  const wasOpen = useRef(open);
  const id = useId();

  // Focus the message field on open; return focus to the launcher on close.
  useEffect(() => {
    if (open) inputRef.current?.focus();
    else if (wasOpen.current) launcherRef.current?.focus();
    wasOpen.current = open;
  }, [open]);

  useEffect(() => {
    logRef.current?.lastElementChild?.scrollIntoView({ block: 'nearest' });
  }, [messages, status, open]);

  useEffect(() => () => abortRef.current?.abort(), []);

  // Phones: keep the sheet (and so the input and Send) above the on-screen keyboard.
  const panelRef = useRef<HTMLElement>(null);
  useEffect(() => {
    const vv = window.visualViewport;
    const panel = panelRef.current;
    if (!open || !vv || !panel) return;
    const fit = () => {
      panel.style.setProperty('--lm-tutor-vv-h', `${Math.round(vv.height)}px`);
      panel.style.setProperty('--lm-tutor-vv-bottom', `${Math.max(0, Math.round(window.innerHeight - vv.height - vv.offsetTop))}px`);
    };
    fit();
    vv.addEventListener('resize', fit);
    vv.addEventListener('scroll', fit);
    return () => {
      vv.removeEventListener('resize', fit);
      vv.removeEventListener('scroll', fit);
    };
  }, [open]);

  const context = (): TutorContextPayload => {
    const ctx: TutorContextPayload = { page, level: level ?? 'beginner' };
    if (page === 1) {
      const { input } = parseForm(form);
      if (input) ctx.learn = input;
    }
    if (page === 2 && live.compare) ctx.compare = live.compare;
    if (page === 3 && live.design) ctx.design = live.design;
    return ctx;
  };

  const send = async (text: string, prior: TutorTurn[]) => {
    const message = text.trim().slice(0, MAX_MESSAGE);
    if (!message || status.kind === 'loading') return;
    // A question that failed has no answer; drop it so turns keep alternating.
    const history = prior[prior.length - 1]?.role === 'user' ? prior.slice(0, -1) : prior;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setMessages([...history, { role: 'user', content: message }]);
    setDraft('');
    setStatus({ kind: 'loading' });
    try {
      const sent = history.slice(-MAX_TURNS_SENT).map((t) => ({ ...t, content: t.content.slice(0, 1500) }));
      const res = await askTutor({ message, history: sent, context: context() }, controller.signal);
      if (controller.signal.aborted) return;
      setMessages([...history, { role: 'user', content: message }, { role: 'assistant', content: res.reply }]);
      setStatus({ kind: 'idle' });
    } catch (err) {
      if (controller.signal.aborted) return;
      const e = err instanceof TutorRequestError ? err : new TutorRequestError('server', 'The tutor could not answer.');
      setStatus({ kind: 'error', error: e.kind, message: e.message, retry: message });
    }
  };

  const submit = (event: FormEvent) => {
    event.preventDefault();
    void send(draft, messages);
  };

  // Retry re-sends the failed question with the conversation before it.
  const retry = () => {
    if (status.kind === 'error') void send(status.retry, messages);
  };

  const onPanelKey = (event: KeyboardEvent) => {
    if (event.key === 'Escape') {
      event.stopPropagation();
      setOpen(false);
    }
  };

  const onInputKey = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      void send(draft, messages);
    }
  };

  const newChat = () => {
    abortRef.current?.abort();
    setMessages([]);
    setStatus({ kind: 'idle' });
    inputRef.current?.focus();
  };

  const starter = STARTERS[page];
  const unavailable = status.kind === 'error' && status.error === 'unavailable';

  return (
    <>
      <button
        ref={launcherRef}
        type="button"
        className="lm-tutor-launcher"
        aria-expanded={open}
        aria-controls={open ? `${id}-panel` : undefined}
        aria-label="Ask the LoRA tutor"
        onClick={() => setOpen(!open)}
        hidden={open}
      >
        <svg viewBox="0 0 24 24" width="22" height="22" aria-hidden fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
          <path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12Z" />
          <path d="M9 10h6M9 14h4" />
        </svg>
        <span className="lm-tutor-launcher-label">Ask the LoRA tutor</span>
      </button>

      {open && (
        <section ref={panelRef} id={`${id}-panel`} className="lm-tutor" role="dialog" aria-modal="false" aria-labelledby={`${id}-title`} onKeyDown={onPanelKey}>
          <header className="lm-tutor-head">
            <h2 id={`${id}-title`}>Ask the LoRA tutor</h2>
            {messages.length > 0 && (
              <button type="button" className="btn btn-ghost small" onClick={newChat}>
                New chat
              </button>
            )}
            <button type="button" className="lm-tutor-close" aria-label="Close the LoRA tutor" onClick={() => setOpen(false)}>
              <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
                <path d="M6 6l12 12M18 6 6 18" />
              </svg>
            </button>
          </header>

          <ol ref={logRef} className="lm-tutor-log" role="log" aria-live="polite" aria-label="Conversation">
            {messages.length === 0 && (
              <li className="lm-tutor-intro">
                <p>Ask about LoRA, federated adapter aggregation, or the experiment on this page. Answers use your current settings and level.</p>
                <button type="button" className="lm-tutor-starter" onClick={() => void send(starter, messages)} disabled={status.kind === 'loading'}>
                  {starter}
                </button>
              </li>
            )}
            {messages.map((m, i) => (
              <li key={i} className="lm-tutor-msg" data-role={m.role}>
                <span className="visually-hidden">{m.role === 'user' ? 'You said:' : 'Tutor:'}</span>
                {m.content}
              </li>
            ))}
            {status.kind === 'loading' && (
              <li className="lm-tutor-msg lm-tutor-pending" data-role="assistant" role="status">
                Thinking…
              </li>
            )}
            {status.kind === 'error' && (
              <li className="lm-tutor-error" role="alert">
                <p>{unavailable ? 'The tutor is unavailable right now. The lessons still work.' : status.message}</p>
                {!unavailable && (
                  <button type="button" className="btn btn-secondary small" onClick={retry}>
                    Try again
                  </button>
                )}
              </li>
            )}
          </ol>

          <form className="lm-tutor-form" onSubmit={submit}>
            <label htmlFor={`${id}-input`} className="visually-hidden">
              Message
            </label>
            <textarea
              ref={inputRef}
              id={`${id}-input`}
              className="input lm-tutor-input"
              rows={2}
              maxLength={MAX_MESSAGE}
              value={draft}
              placeholder="Ask a question…"
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={onInputKey}
              aria-describedby={`${id}-count`}
            />
            <div className="lm-tutor-actions">
              <span id={`${id}-count`} className="small muted">
                {draft.length}/{MAX_MESSAGE}
              </span>
              <button type="submit" className="btn btn-primary" disabled={!draft.trim() || status.kind === 'loading'}>
                Send
              </button>
            </div>
          </form>
        </section>
      )}
    </>
  );
}
