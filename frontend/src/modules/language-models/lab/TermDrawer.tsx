import { useEffect, useRef } from 'react';
import { CloseIcon } from '../../../components/Icons';
import { ApiErrorState, LoadingState } from '../../../components/StatusMessage';
import { useLab } from './LabContext';
import { MathBlock, Rich, toPlain } from './Math';

export const GLOSSARY_DRAWER_ID = 'lm-glossary-drawer';

/**
 * Side drawer with a term's paper explanation, or the full glossary. It opens below the sticky
 * module toolbar so the toolbar's Glossary button can close it again.
 */
export function TermDrawer() {
  const { drawer, closeDrawer, openTerm, openGlossary, glossary, term } = useLab();
  const closeRef = useRef<HTMLButtonElement>(null);
  const drawerRef = useRef<HTMLDivElement>(null);
  const open = Boolean(drawer);

  // X and Escape close the drawer; focus returns to the Glossary button if it was inside the drawer.
  const close = () => {
    const wasInside = drawerRef.current?.contains(document.activeElement);
    closeDrawer();
    if (wasInside) document.querySelector<HTMLElement>('[data-glossary-toggle]')?.focus();
  };
  const closeLatest = useRef(close);
  closeLatest.current = close;

  useEffect(() => {
    if (!drawer) return;
    closeRef.current?.focus();
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && closeLatest.current();
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [drawer]);

  // Start the drawer just below the toolbar's current bottom edge (it is sticky, so this changes
  // while the page scrolls until the toolbar pins).
  useEffect(() => {
    if (!open) return;
    const place = () => {
      const tb = document.querySelector('.lm-toolbar');
      const top = tb ? Math.max(0, Math.round(tb.getBoundingClientRect().bottom)) : 0;
      drawerRef.current?.style.setProperty('--lm-drawer-top', `${top}px`);
    };
    place();
    window.addEventListener('scroll', place, { passive: true });
    window.addEventListener('resize', place);
    return () => {
      window.removeEventListener('scroll', place);
      window.removeEventListener('resize', place);
    };
  }, [open]);

  if (!drawer) return null;
  const t = drawer.kind === 'term' ? term(drawer.id) : undefined;
  const title = drawer.kind === 'glossary' ? 'Glossary' : t?.label ?? 'Term';

  return (
    <div
      ref={drawerRef}
      id={drawer.kind === 'glossary' ? GLOSSARY_DRAWER_ID : undefined}
      role="dialog"
      aria-modal="false"
      aria-label={toPlain(title)}
      className="lm-drawer"
    >
      <div className="lm-drawer-head">
        <h2>
          <Rich text={title} />
        </h2>
        <button ref={closeRef} type="button" className="btn btn-secondary lm-icon-btn" aria-label="Close" onClick={close}>
          <CloseIcon />
        </button>
      </div>

      {glossary.status === 'loading' && <LoadingState label="Loading terms…" />}
      {glossary.status === 'error' && <ApiErrorState error={glossary.error} />}

      {glossary.status === 'ready' && drawer.kind === 'glossary' && (
        <>
          <p className="muted small">Key terms for LoRA and federated adapter aggregation.</p>
          <ul className="lm-glossary">
            {glossary.terms.map((g) => (
              <li key={g.id}>
                <button type="button" onClick={() => openTerm(g.id)}>
                  <strong>
                    <Rich text={g.label} />
                  </strong>
                  <span className="muted small">
                    <Rich text={g.short} />
                  </span>
                </button>
              </li>
            ))}
          </ul>
        </>
      )}

      {glossary.status === 'ready' && drawer.kind === 'term' && !t && <p>This term is not in the glossary.</p>}
      {t && (
        <>
          <span className="lm-chip">Paper: {t.reference}</span>
          <div>
            <div className="lm-kicker">In short</div>
            <p>
              <Rich text={t.short} />
            </p>
          </div>
          {/* One definition per term at every level; the supplemental text is shown at every level too. */}
          {t.long && t.long !== t.short && (
            <div>
              <div className="lm-kicker">From the paper</div>
              <p>
                <Rich text={t.long} />
              </p>
            </div>
          )}
          <MathBlock tex={t.equation} label={`Equation: ${t.equation_plain}`} />
          {t.analogy && (
            <div className="lm-analogy">
              <div className="lm-kicker">Analogy</div>
              <p>
                <Rich text={t.analogy} />
              </p>
            </div>
          )}
          <button type="button" className="btn btn-ghost lm-link-btn" onClick={openGlossary}>
            Browse all terms →
          </button>
        </>
      )}
    </div>
  );
}
