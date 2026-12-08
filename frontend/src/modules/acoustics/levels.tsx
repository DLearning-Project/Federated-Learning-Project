import { useEffect, useRef, type ReactNode } from 'react';
import { useModuleState } from '../../app/AppStateContext';
import { CloseIcon } from '../../components/Icons';
import type { LearningLevel } from './types';

/**
 * The module's own three learning levels, mapped to Bloom's taxonomy
 * (https://tips.uark.edu/using-blooms-taxonomy/). Developer View is not a level.
 *
 * The chosen level and whether the welcome dialog was dismissed are kept in
 * localStorage (only these two values); everything else follows the app's
 * in-memory state, so settings survive switching levels.
 */

export const LEVELS: { id: LearningLevel; label: string; bloom: string; blurb: string; goal: string }[] = [
  { id: 'beginner', label: 'Beginner', bloom: 'Remember & Understand', blurb: "I'm new to federated learning.", goal: 'Learn how underwater sounds become knowledge shared across listening stations.' },
  { id: 'intermediate', label: 'Intermediate', bloom: 'Apply & Analyze', blurb: 'I know the basics and want to experiment.', goal: 'Use preconfigured tools and real measured results to see why things change.' },
  { id: 'advanced', label: 'Advanced', bloom: 'Evaluate & Create', blurb: 'I want to design and evaluate experiments.', goal: 'Design an experiment, predict the outcome, judge the evidence and propose a deployment.' },
];

const STORE_LEVEL = 'fl-explorer.acoustics.level';
const STORE_WELCOME = 'fl-explorer.acoustics.welcomeDismissed';

function read(key: string): string | null {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function write(key: string, value: string) {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    /* storage blocked: the in-memory value still works */
  }
}

export function useLevel(): [LearningLevel, (l: LearningLevel) => void] {
  const saved = read(STORE_LEVEL);
  const initial: LearningLevel = saved === 'intermediate' || saved === 'advanced' ? saved : 'beginner';
  const [level, setLevel] = useModuleState<LearningLevel>('ac.level', initial);
  return [
    level,
    (l) => {
      write(STORE_LEVEL, l);
      setLevel(l);
      window.scrollTo({ top: 0 });
    },
  ];
}

export function useWelcome(): [boolean, (open: boolean) => void] {
  const [open, setOpen] = useModuleState<boolean>('ac.welcomeOpen', read(STORE_WELCOME) !== '1');
  return [
    open,
    (o) => {
      if (!o) write(STORE_WELCOME, '1');
      setOpen(o);
    },
  ];
}

/** Completed activities (quiz answers, predictions); in-memory for the session. */
export function useCompleted(): [string[], (id: string) => void] {
  const [done, setDone] = useModuleState<string[]>('ac.completed', []);
  return [done, (id) => setDone((d) => (d.includes(id) ? d : [...d, id]))];
}

export function LevelBar({ level, setLevel, onHelp }: { level: LearningLevel; setLevel: (l: LearningLevel) => void; onHelp: () => void }) {
  const i = LEVELS.findIndex((l) => l.id === level);
  return (
    <div className="ac-levelbar">
      <div className="ac-levelbar-where" aria-live="polite">
        <strong>{LEVELS[i].bloom}</strong>
        <span className="small muted">Level {i + 1} of 3</span>
      </div>
      <div className="segmented" role="group" aria-label="Learning level">
        {LEVELS.map((l, k) => (
          <button key={l.id} type="button" aria-pressed={level === l.id} onClick={() => setLevel(l.id)}>
            {k + 1}. {l.label}
          </button>
        ))}
      </div>
      <div className="ac-levelbar-actions">
        <button type="button" className="btn btn-ghost" onClick={onHelp}>
          Getting started
        </button>
      </div>
    </div>
  );
}

export function LevelIntro({ level, objectives, children }: { level: LearningLevel; objectives: string[]; children?: ReactNode }) {
  const l = LEVELS.find((x) => x.id === level)!;
  return (
    <section className="ac-level-intro" aria-labelledby={`ac-${level}-title`}>
      <span className="eyebrow">
        {l.label} · {l.bloom}
      </span>
      <h2 id={`ac-${level}-title`}>{l.goal}</h2>
      {children}
      <div>
        <h3 style={{ fontSize: 'var(--text-control)' }}>By the end of this level you can:</h3>
        <ol className="ac-objectives">
          {objectives.map((o) => (
            <li key={o}>{o}</li>
          ))}
        </ol>
      </div>
    </section>
  );
}

export function LevelFooter({ level, setLevel, message }: { level: LearningLevel; setLevel: (l: LearningLevel) => void; message: ReactNode }) {
  const i = LEVELS.findIndex((l) => l.id === level);
  const prev = LEVELS[i - 1];
  const next = LEVELS[i + 1];
  return (
    <nav className="ac-level-footer" aria-label="Level navigation">
      <div style={{ maxWidth: '40rem' }}>{message}</div>
      <div className="btn-row">
        {prev && (
          <button type="button" className="btn btn-secondary" onClick={() => setLevel(prev.id)}>
            ← Back to {prev.label}
          </button>
        )}
        {next ? (
          <button type="button" className="btn btn-primary" onClick={() => setLevel(next.id)}>
            Continue to {next.label} →
          </button>
        ) : (
          <button type="button" className="btn btn-secondary" onClick={() => setLevel('beginner')}>
            Return to the foundations
          </button>
        )}
      </div>
    </nav>
  );
}

export function WelcomeDialog({ level, onStart, onClose }: { level: LearningLevel; onStart: (l: LearningLevel) => void; onClose: () => void }) {
  const [choice, setChoice] = useModuleState<LearningLevel>('ac.welcomeChoice', level);
  const startRef = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    startRef.current?.focus();
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose();
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);

  return (
    <div className="ac-backdrop">
      <div role="dialog" aria-modal="true" aria-labelledby="ac-welcome-title" className="ac-modal">
        <div className="ac-modal-head">
          <span className="eyebrow">Module 2 · Underwater acoustics</span>
          <button type="button" className="btn btn-ghost" aria-label="Close" onClick={onClose}>
            <CloseIcon />
          </button>
        </div>
        <h2 id="ac-welcome-title">Welcome to Underwater Acoustics!</h2>
        <p>
          Imagine three underwater listening stations, each hearing different vessels. How can they learn from one another without sending all their recordings to
          a central server?
        </p>
        <p className="small">In this module you will learn:</p>
        <ul className="small" style={{ margin: 0 }}>
          <li>how a CNN interprets underwater sounds,</li>
          <li>how FedAvg combines locally trained models,</li>
          <li>how the data each station holds affects the shared model, using real measured training runs.</li>
        </ul>
        <fieldset className="choice-list" style={{ border: 0, padding: 0, margin: 0 }}>
          <legend className="field-label" style={{ marginBottom: 'var(--space-2)' }}>
            Choose your starting point
          </legend>
          {LEVELS.map((l) => (
            <label key={l.id} className="quiz-option" style={{ alignItems: 'flex-start' }}>
              <input type="radio" name="ac-start" checked={choice === l.id} onChange={() => setChoice(l.id)} />
              <span>
                <strong>{l.label}</strong> <span className="muted">· {l.bloom}</span>
                <br />
                <span className="small">{l.blurb}</span>
              </span>
            </label>
          ))}
        </fieldset>
        <div className="btn-row">
          <button ref={startRef} type="button" className="btn btn-primary" onClick={() => onStart(choice)}>
            Let's get started
          </button>
        </div>
        <p className="small muted">You can change your level at any time, and every card has a {'</>'} Developer button that shows the real code and data behind it.</p>
      </div>
    </div>
  );
}
