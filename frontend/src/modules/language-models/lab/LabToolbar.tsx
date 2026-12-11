import { useEffect, useRef } from 'react';

import type { Level } from '../types';
import { useLab, type PageNumber } from './LabContext';
import { ListboxSelect } from './ListboxSelect';
import { GLOSSARY_DRAWER_ID } from './TermDrawer';

/** `short` is the visible tab label; the button's accessible name is always the full title. */
export const PAGES: { n: PageNumber; title: string; short: string }[] = [
  { n: 1, title: 'Learn LoRA', short: 'Learn LoRA' },
  { n: 2, title: 'Compare FedIT, FLoRA, FFA-LoRA, and FLoRIST methods', short: 'Compare methods' },
  { n: 3, title: 'Design a FLoRIST rank-selection rule', short: 'Design a rule' },
];

export const LEVELS: { id: Level; label: string; blurb: string }[] = [
  { id: 'beginner', label: 'Beginner', blurb: 'Learn the core concepts through simple explanations and interactive examples.' },
  { id: 'student', label: 'Intermediate', blurb: 'Explore how the algorithms work through key equations and matrix visualizations.' },
  { id: 'researcher', label: 'Advanced', blurb: 'Dive into mathematical foundations and algorithm implementations.' },
];

/**
 * The toolbar is sticky. On narrow screens the app's top bar is sticky too, so the toolbar pins
 * directly below it: this measures the top bar (read-only; it belongs to the shared layout) and
 * sets --lm-sticky-top on the toolbar. On desktop the top bar is hidden and the offset is 0.
 */
function useStickyOffset() {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const topbar = document.querySelector<HTMLElement>('.topbar');
    const update = () => {
      const cs = topbar ? getComputedStyle(topbar) : null;
      const pinned = cs && cs.display !== 'none' && (cs.position === 'sticky' || cs.position === 'fixed');
      el.style.setProperty('--lm-sticky-top', `${pinned && topbar ? topbar.getBoundingClientRect().height : 0}px`);
    };
    update();
    const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(update) : null;
    if (topbar) ro?.observe(topbar);
    window.addEventListener('resize', update);
    return () => {
      ro?.disconnect();
      window.removeEventListener('resize', update);
    };
  }, []);
  return ref;
}

/** Module toolbar: the three-page learning path, audience level, and glossary. */
export function LabToolbar() {
  const { page, setPage, level, setLevel, openGlossary, closeDrawer, drawer } = useLab();
  const glossaryOpen = drawer?.kind === 'glossary';
  const ref = useStickyOffset();
  return (
    <div ref={ref} className="lm-toolbar">
      <nav aria-label="FLoRIST Lab pages" className="lm-path">
        <ol>
          {PAGES.map((p) => (
            <li key={p.n}>
              <button
                type="button"
                className={`lm-path-step${p.n === page ? ' current' : ''}`}
                aria-current={p.n === page ? 'page' : undefined}
                aria-label={p.title}
                onClick={() => setPage(p.n)}
              >
                <span className="lm-path-num" aria-hidden>
                  {p.n}
                </span>
                <span className="lm-path-short" aria-hidden>
                  {p.short}
                </span>
              </button>
            </li>
          ))}
        </ol>
      </nav>
      <div className="lm-toolbar-right">
        {/* Narrow screens: the current level in a compact selector beside Glossary. */}
        <div className="lm-level-compact">
          <ListboxSelect label="Level" value={level ?? 'beginner'} options={LEVELS.map((l) => ({ value: l.id, label: l.label }))} onChange={(v) => setLevel(v as Level)} />
        </div>
        <div className="segmented lm-level-segmented" role="group" aria-label="Explanation level">
          {LEVELS.map((l) => (
            <button key={l.id} type="button" aria-pressed={level === l.id} onClick={() => setLevel(l.id)}>
              {l.label}
            </button>
          ))}
        </div>
        {/* Toggles the glossary drawer (X and Escape also close it). The drawer opens below this
            sticky toolbar, so the button stays reachable while it is open. */}
        <button
          type="button"
          className="btn lm-glossary-btn"
          data-glossary-toggle
          aria-expanded={glossaryOpen}
          aria-controls={glossaryOpen ? GLOSSARY_DRAWER_ID : undefined}
          onClick={glossaryOpen ? closeDrawer : openGlossary}
        >
          Glossary
        </button>
      </div>
    </div>
  );
}
