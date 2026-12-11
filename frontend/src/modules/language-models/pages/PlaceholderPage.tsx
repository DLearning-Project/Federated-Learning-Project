import { Card, PageHeader } from '../../../components/Card';
import { useLab } from '../lab/LabContext';
import { Rich } from '../lab/Math';

/** A page of the learning path that is planned but not built yet. */
export function PlaceholderPage({ number, title, lead, planned }: { number: 2 | 3; title: string; lead: string; planned: string[] }) {
  const { setPage } = useLab();
  return (
    <div className="page">
      <PageHeader eyebrow="Coming next" accent="var(--accent-language-models)" title={title} lead={<Rich text={lead} />} />
      <Card title="Planned for this page">
        <ul className="lm-list">
          {planned.map((p) => (
            <li key={p}>
              <Rich text={p} />
            </li>
          ))}
        </ul>
        <p className="small muted">This page is not built yet.</p>
        <div className="lm-row">
          <button type="button" className="btn btn-secondary" onClick={() => setPage((number - 1) as 1 | 2)}>
            ← Previous page
          </button>
        </div>
      </Card>
    </div>
  );
}
