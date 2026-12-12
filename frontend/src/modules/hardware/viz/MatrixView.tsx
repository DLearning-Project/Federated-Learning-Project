import { DEVICES } from '../engine/devices';
import { DATASETS, skewWord } from '../engine/datasets';
import { Term } from './Term';
import { aggregationWeights, bytesFor, fmtBytes, fmtCount, layerParams, modelById, modelParams, sentValues, shapeText } from '../engine/matrix';
import { roundStack, STATUS_TEXT, type SimResult, type Status, type TwinConfig } from '../engine/simulate';

export interface Selection {
  client: number;
  round: number;
}

/**
 * The interactive matrix: rows are clients, columns are rounds, and each cell shows whether that client's
 * update reached the server. Select a cell to see the update tensor behind it and how the round's
 * stacked matrix U is built and averaged.
 */
export function MatrixView({ config, result, selected, onSelect }: { config: TwinConfig; result: SimResult; selected: Selection; onSelect: (s: Selection) => void }) {
  const model = modelById(config.modelId);
  const round = result.rounds[selected.round - 1];
  const client = result.clients[selected.client];
  const cell = round?.cells[selected.client];
  const [m, p] = round ? roundStack(config, round) : [0, 0];
  const nks = result.clients.filter((_, i) => round?.weights[i] > 0).map((c) => c.nk);
  const params = modelParams(model);
  const compression = { precision: config.precision, keep: config.keep };

  // Stack drawing: height ∝ participants (as a share of all clients), width ∝ log10 of the values sent.
  const total = result.clients.length || 1;
  const sw = 40 + 22 * Math.max(0, Math.log10(Math.max(1, p)) - 3);
  const sh = 16 + (96 * m) / total;

  return (
    <div className="dt-matrix">
      <div className="dt-grid-wrap">
        <ul className="legend dt-legend top" aria-label="Cell legend">
          {(Object.keys(STATUS_TEXT) as Status[]).map((s) => (
            <li key={s}>
              <span className={`dt-cell ${s} static`} aria-hidden>
                {STATUS_TEXT[s].glyph}
              </span>{' '}
              {STATUS_TEXT[s].label}
            </li>
          ))}
        </ul>
        <table className="dt-grid">
          <caption className="small muted">Rows: clients. Columns: rounds. Select a cell.</caption>
          <thead>
            <tr>
              <th scope="col">Client</th>
              {result.rounds.map((r) => (
                <th key={r.round} scope="col" className={r.round === selected.round ? 'sel' : ''}>
                  {r.round}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {result.clients.map((c, i) => (
              <tr key={c.id}>
                <th scope="row">
                  <span className="dt-dot sm" style={{ background: DEVICES[c.cls].fill }} aria-hidden>
                    {DEVICES[c.cls].letter}
                  </span>{' '}
                  {c.id}
                </th>
                {result.rounds.map((r) => {
                  const s: Status = r.cells[i].status;
                  const isSel = i === selected.client && r.round === selected.round;
                  return (
                    <td key={r.round}>
                      <button
                        type="button"
                        className={`dt-cell ${s} ${isSel ? 'selected' : ''} ${r.round === selected.round ? 'col' : ''}`}
                        aria-pressed={isSel}
                        aria-label={`${c.id}, round ${r.round}: ${STATUS_TEXT[s].label}`}
                        onClick={() => onSelect({ client: i, round: r.round })}
                      >
                        {STATUS_TEXT[s].glyph}
                      </button>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="dt-tensor">
        <h3>Round {selected.round}: the stacked update U</h3>
        <svg viewBox="0 0 330 150" role="img" className="dt-svg" aria-label={`U has shape ${m} by ${fmtCount(p)}. Averaged with FedAvg weights it becomes 1 by ${fmtCount(p)}.`}>
          <rect x={10} y={20} width={sw} height={sh} fill="var(--color-yellow)" stroke="var(--color-ink)" strokeWidth={1.5} />
          <text x={10 + sw / 2} y={14} textAnchor="middle" fontSize={13} fontWeight={600} fill="var(--color-ink)">
            U
          </text>
          <text x={10 + sw / 2} y={20 + sh + 16} textAnchor="middle" fontSize={13} fill="var(--color-ink)">
            {m} × {fmtCount(p)}
          </text>
          <text x={10 + sw + 24} y={20 + sh / 2 + 5} fontSize={20} fill="var(--color-ink)">
            →
          </text>
          <rect x={10 + sw + 56} y={20 + sh / 2 - 4} width={sw} height={8} fill="var(--color-orange)" stroke="var(--color-ink)" strokeWidth={1.5} />
          <text x={10 + sw + 56 + sw / 2} y={14 + sh / 2 - 4} textAnchor="middle" fontSize={13} fontWeight={600} fill="var(--color-ink)">
            w
          </text>
          <text x={10 + sw + 56 + sw / 2} y={20 + sh / 2 + 24} textAnchor="middle" fontSize={13} fill="var(--color-ink)">
            1 × {fmtCount(p)}
          </text>
        </svg>
        <p className="small">
          {m === 0 ? (
            'No client contributed this round, so there is nothing to average and the global model stays unchanged.'
          ) : (
            <>
              <strong>{m}</strong> of {result.clients.length} clients contributed, so U has {m} rows. FedAvg averages them with <Term id="weights">weights nₖ / N</Term> ({aggregationWeights(nks).map((w) => w.toFixed(2)).join(', ')}) into one row. Rows from late, offline or
              out-of-memory clients are simply missing, which is why U changes shape from round to round.
            </>
          )}
        </p>
      </div>

      <div className="dt-update">
        <h3>
          {client ? `${client.id}, round ${selected.round}` : 'Select a cell'}: {cell ? STATUS_TEXT[cell.status].label : ''}
        </h3>
        {cell && cell.status !== 'oom' && cell.status !== 'offline' && (
          <p className="small">
            Trains {cell.trainS.toFixed(0)} s, sends {cell.commS.toFixed(1)} s, {cell.energyWh.toFixed(2)} Wh. Sample count n<sub>k</sub> = {client.nk}.
          </p>
        )}
        {cell?.status === 'oom' && (
          <p className="small">
            {model.label} needs about {model.trainMemGb} GB to train; this device has {config.limits.memoryCapGb ?? DEVICES[client.cls].memGb} GB.
          </p>
        )}
        {client && client.skew >= 0.15 && (
          <div className="dt-mix">
            <svg viewBox={`0 0 ${client.classMix.length * 26 + 8} 66`} role="img" className="dt-mixsvg" aria-label={`Class mix of ${client.id}: ${client.classMix.map((v, k) => `${DATASETS[config.dataset].classes[k]} ${(v * 100).toFixed(0)} percent`).join(', ')}`}>
              {client.classMix.map((v, k) => (
                <g key={k}>
                  <rect x={4 + k * 26} y={48 - 44 * v} width={20} height={Math.max(1, 44 * v)} fill="var(--color-orange)" stroke="var(--color-ink)" />
                  <text x={14 + k * 26} y={62} textAnchor="middle" fontSize={10} fill="var(--color-muted)">
                    {DATASETS[config.dataset].classes[k].slice(0, 3)}
                  </text>
                </g>
              ))}
            </svg>
            <p className="small">
              <strong>Local data:</strong> {client.nk.toLocaleString()} {DATASETS[config.dataset].label} samples, {skewWord(client.skew)} (<Term id="noniid" />). The more different the devices’ data, the more their updates disagree when averaged.
            </p>
          </div>
        )}
        <div className="dt-grid-wrap">
        <table className="dt-table">
          <thead>
            <tr>
              <th scope="col">Layer tensor</th>
              <th scope="col">Shape</th>
              <th scope="col">Values</th>
              <th scope="col">Sent</th>
            </tr>
          </thead>
          <tbody>
            {model.layers.map((l) => (
              <tr key={l.name}>
                <th scope="row">{l.name}</th>
                <td>{shapeText(l)}</td>
                <td>{fmtCount(layerParams(l))}</td>
                <td>{fmtBytes(bytesFor(layerParams(l), compression))}</td>
              </tr>
            ))}
          </tbody>
          <tfoot>
            <tr>
              <th scope="row">Whole update</th>
              <td>flattened: {fmtCount(sentValues(params, compression))} values</td>
              <td>{fmtCount(params)}</td>
              <td>{fmtBytes(result.updateBytes)}</td>
            </tr>
          </tfoot>
        </table>
        </div>
        <p className="small muted">
          {config.precision} values{config.keep < 1 ? `, keeping the largest ${Math.round(config.keep * 100)}% (plus a 4-byte index each)` : ', nothing dropped'}.
        </p>
      </div>
    </div>
  );
}
