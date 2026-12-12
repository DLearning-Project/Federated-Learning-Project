import { CONCEPTS } from '../engine/lessons';
import { exchangeMatrix } from '../engine/matrix';
import type { SimResult, TwinConfig } from '../engine/simulate';
import { Details } from '../../../components/Details';
import { Term } from './Term';
import type { Selection } from './MatrixView';

const short = (id: string): string => (id === 'Server' ? 'S' : `${id[0].toUpperCase()}${id.split('-')[1]}`);

/**
 * The topology as a matrix. Centralized: who is linked to whom (● = direct exchange).
 * Decentralized: the mixing matrix, i.e. how much each device (row) takes from each device (column) when it averages.
 */
export function ConnectivityView({ config, result, selected, onSelect }: { config: TwinConfig; result: SimResult; selected: Selection; onSelect: (s: Selection) => void }) {
  const em = exchangeMatrix(config.topology, result.clients);
  const off = em.hasServer ? 1 : 0;
  const links = em.adjacency.reduce((s, r) => s + r.reduce((a, b) => a + b, 0), 0) / 2;
  const n = result.clients.length;
  const showNumbers = em.mixing !== null && n <= 8;
  const effective = em.fallback ? 'star' : config.topology;
  const concept = CONCEPTS.find((c) => c.id === (effective === 'star' ? 'centralized' : effective === 'hierarchical' ? 'tree' : 'decentralized'));
  const selRow = selected.client + off;

  return (
    <div className="dt-conn">
      <p className="small">
        {em.mixing ? (
          <>
            Each row is a device and shows how much it takes from every other device (and from itself) when it averages. This is the <Term id="mixing" />: every row adds up to 1. Darker means a larger weight.
          </>
        ) : (
          <>
            A ● means two devices exchange updates directly. <strong>S</strong> is the server. Here the server does the <Term id="aggregation">averaging</Term>, so devices only ever talk to the server{config.topology === 'hierarchical' && !em.fallback ? ' or to their edge desktop' : ''}.
          </>
        )}{' '}
        <strong>{links}</strong> direct links in total{!em.hasServer && n > 1 ? ` (a full mesh of ${n} devices would have ${(n * (n - 1)) / 2})` : ''}.
      </p>
      <p className="small muted">Rows and columns are devices. Select a row name to look at that device in the matrix above.</p>
      <div className="dt-grid-wrap">
        <table className="dt-grid dt-conn-grid">
          <caption className="visually-hidden">Rows and columns are devices.</caption>
          <thead>
            <tr>
              <th scope="col" />
              {em.labels.map((l) => (
                <th key={l} scope="col" title={l}>
                  {short(l)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {em.labels.map((l, i) => (
              <tr key={l} className={i === selRow ? 'dt-rowsel' : ''}>
                <th scope="row">
                  {i < off ? (
                    <span title="Server">{short(l)}</span>
                  ) : (
                    <button type="button" className="dt-rowbtn" aria-pressed={i === selRow} onClick={() => onSelect({ ...selected, client: i - off })}>
                      {short(l)}
                    </button>
                  )}
                </th>
                {em.labels.map((m, j) => {
                  const w = em.mixing ? em.mixing[i][j] : em.adjacency[i][j];
                  const on = w > 0;
                  return (
                    <td
                      key={m}
                      className={`dt-conn-cell ${on ? 'on' : ''}`}
                      title={on ? (em.mixing ? `${l} takes ${(w * 100).toFixed(0)}% from ${m}` : `${l} and ${m} exchange updates`) : `${l} and ${m} do not exchange updates`}
                      style={on ? { background: `color-mix(in srgb, var(--color-ink) ${Math.round((em.mixing ? 12 + 70 * w : 30))}%, var(--color-surface))` } : undefined}
                    >
                      {on ? (showNumbers ? w.toFixed(2).replace(/^0/, '') : em.mixing ? <span className="visually-hidden">{w.toFixed(2)}</span> : '●') : <span className="visually-hidden">0</span>}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {concept && (
        <Details summary="The formal view">
          <p className="small">{concept.formal}</p>
        </Details>
      )}
    </div>
  );
}
