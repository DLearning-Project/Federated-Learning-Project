import { useRef, type ReactNode } from 'react';
import { useModuleState } from '../../../app/AppStateContext';

export interface Step {
  id: string;
  title: string;
  /** One line under the title: what this page is for. */
  intro?: string;
  content: ReactNode;
}

/**
 * A short sequence of pages, one idea each, like the Language Models lab: numbered tabs, "Page N of M",
 * Previous / Next at the bottom. The current page is remembered per level.
 */
export function Stepper({ steps, storageKey, footer }: { steps: Step[]; storageKey: string; footer?: ReactNode }) {
  const [saved, setSaved] = useModuleState<number>(storageKey, 1);
  const topRef = useRef<HTMLDivElement>(null);
  const n = steps.length;
  const cur = Math.min(Math.max(saved, 1), n);
  const step = steps[cur - 1];

  const go = (k: number) => {
    setSaved(k);
    window.requestAnimationFrame(() => topRef.current?.scrollIntoView({ block: 'start', behavior: 'smooth' }));
  };

  return (
    <div className="dt-stepper">
      <div ref={topRef} className="dt-stepper-top">
        <nav aria-label="Pages in this level" className="dt-stepper-tabs">
          {steps.map((s, i) => (
            <button key={s.id} type="button" className="dt-stepper-tab" aria-current={i + 1 === cur ? 'step' : undefined} onClick={() => go(i + 1)}>
              <span className="dt-stepper-num" aria-hidden>
                {i + 1}
              </span>
              {s.title}
            </button>
          ))}
        </nav>
        <p className="small muted">
          Page {cur} of {n} · {step.title}
        </p>
      </div>

      <section key={step.id} className="dt-stepbody" aria-labelledby={`dt-step-${step.id}`}>
        <header>
          <h2 id={`dt-step-${step.id}`}>{step.title}</h2>
          {step.intro && <p className="muted">{step.intro}</p>}
        </header>
        {step.content}
      </section>

      <div className="dt-stepper-foot">
        <button type="button" className="btn btn-secondary" disabled={cur === 1} onClick={() => go(cur - 1)}>
          ← Previous
        </button>
        {cur < n ? (
          <button type="button" className="btn btn-primary" onClick={() => go(cur + 1)}>
            Next: {steps[cur].title} →
          </button>
        ) : (
          <div className="btn-row">{footer}</div>
        )}
      </div>
    </div>
  );
}
