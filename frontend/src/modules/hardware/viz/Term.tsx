import { useId, useState, type ReactNode } from 'react';
import { GLOSSARY, type TermId } from '../engine/glossary';

/** Lower-cases the first letter for use inside a sentence, but leaves names like FedAvg alone. */
const inSentence = (t: string): string => (/^[A-Z][a-z]/.test(t) ? t[0].toLowerCase() + t.slice(1) : t);

/** A word with a short definition that opens in place (tap or Enter). Works on touch screens and with a keyboard. */
export function Term({ id, children }: { id: TermId; children?: ReactNode }) {
  const [open, setOpen] = useState(false);
  const uid = useId();
  const g = GLOSSARY[id];
  return (
    <>
      <button type="button" className="dt-term" aria-expanded={open} aria-controls={uid} onClick={() => setOpen((o) => !o)}>
        {children ?? inSentence(g.term)}
      </button>
      {open && (
        <span id={uid} role="note" className="dt-termdef">
          <strong>{g.term}.</strong> {g.def}
        </span>
      )}
    </>
  );
}

/** Every term in one place. */
export function GlossaryList() {
  return (
    <dl className="dt-glossary">
      {Object.values(GLOSSARY).map((g) => (
        <div key={g.term}>
          <dt>{g.term}</dt>
          <dd>{g.def}</dd>
        </div>
      ))}
    </dl>
  );
}
