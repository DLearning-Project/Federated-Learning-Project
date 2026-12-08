import katex from 'katex';
import 'katex/dist/katex.min.css';
import type { ReactNode } from 'react';
import { Card } from '../../../components/Card';

/** Building blocks shared by every acoustics card: numbered titles, guided callouts, provenance, math. */

export function NumTitle({ n, children }: { n: string; children: ReactNode }) {
  return (
    <>
      <span className="ac-num" aria-hidden>
        {n}
      </span>
      {children}
    </>
  );
}

export function Callout({ title, children, kind = 'notice' }: { title: string; children: ReactNode; kind?: 'notice' | 'takeaway' }) {
  return (
    <div className={`ac-callout ${kind === 'takeaway' ? 'ac-takeaway' : ''}`}>
      <span className="ac-callout-title">{title}</span>
      <div className="small">{children}</div>
    </div>
  );
}

export const Notice = ({ children }: { children: ReactNode }) => <Callout title="What should you notice?">{children}</Callout>;
export const TryThis = ({ children }: { children: ReactNode }) => <Callout title="Try this">{children}</Callout>;
export const Takeaway = ({ children }: { children: ReactNode }) => (
  <Callout title="Key takeaway" kind="takeaway">
    {children}
  </Callout>
);

export type DataSource = 'QiandaoEar22' | 'Measured training run' | 'Illustrative example' | 'Synthetic signal' | 'Your input' | 'Real model code';
export type Computation = 'Live' | 'Precomputed' | 'Static';

/** "Data source / computation" label shown next to every visualization (spec §12). */
export function Provenance({ source, computation, note }: { source: DataSource; computation: Computation; note?: ReactNode }) {
  return (
    <p className="ac-provenance" aria-label={`Data source: ${source}. Computation: ${computation}.`}>
      <span>
        Data source: <b>{source}</b>
      </span>
      <span>
        Computation: <b>{computation}</b>
      </span>
      {note && <span>{note}</span>}
    </p>
  );
}

/** A guided card: the standard structure of spec §7 on top of the shared Card. */
export function LearningCard({
  id,
  n,
  title,
  objective,
  actions,
  children,
}: {
  id?: string;
  n: string;
  title: ReactNode;
  objective?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
}) {
  return (
    <div id={id} style={{ scrollMarginTop: '6rem' }}>
      <Card title={<NumTitle n={n}>{title}</NumTitle>} subtitle={objective} actions={actions && <div className="ac-card-actions">{actions}</div>}>
        {children}
      </Card>
    </div>
  );
}

const cache = new Map<string, string>();

/** KaTeX: inline by default, display with `block`. Output includes MathML for screen readers. */
export function Tex({ tex, block = false }: { tex: string; block?: boolean }) {
  const key = `${block ? 'D' : 'I'}${tex}`;
  let html = cache.get(key);
  if (html === undefined) {
    html = katex.renderToString(tex, { displayMode: block, throwOnError: false, output: 'htmlAndMathml', strict: 'ignore' });
    cache.set(key, html);
  }
  return block ? <div dangerouslySetInnerHTML={{ __html: html }} /> : <span dangerouslySetInnerHTML={{ __html: html }} />;
}

/** Plain-language term with a hover/focus definition (native tooltip + accessible description). */
export function Term({ children, def }: { children: ReactNode; def: string }) {
  return (
    <abbr title={def} tabIndex={0} style={{ textDecorationStyle: 'dotted', cursor: 'help' }}>
      {children}
    </abbr>
  );
}
