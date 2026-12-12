import { useEffect, useState } from 'react';
import { GLOSSARY } from '../engine/glossary';

/** All glossary terms in a side panel, with a filter. Opens from the "Glossary" button; Escape closes it. */
export function GlossaryDrawer({ onClose }: { onClose: () => void }) {
  const [q, setQ] = useState('');
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose();
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);
  const items = Object.values(GLOSSARY).filter((g) => `${g.term} ${g.def}`.toLowerCase().includes(q.trim().toLowerCase()));
  return (
    <aside id="dt-drawer" className="dt-drawer" aria-label="Glossary" tabIndex={-1}>
      <div className="dt-drawer-head">
        <strong>Glossary</strong>
        <button type="button" className="btn btn-ghost" onClick={onClose} aria-label="Close glossary (Escape)">
          Close
        </button>
      </div>
      <label>
        <span className="field-label">Find a term</span>
        <input className="input" type="search" value={q} onChange={(e) => setQ(e.target.value)} placeholder="e.g. straggler" />
      </label>
      <dl className="dt-glossary one">
        {items.map((g) => (
          <div key={g.term}>
            <dt>{g.term}</dt>
            <dd>{g.def}</dd>
          </div>
        ))}
      </dl>
      {items.length === 0 && <p className="small muted">No term matches “{q}”.</p>}
    </aside>
  );
}
