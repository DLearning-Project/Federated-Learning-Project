import { useId, useState, type ReactNode } from 'react';

import { formatBytes, formatInt } from '../../../components/format';
import { ChevronIcon } from '../../../components/Icons';

import type { Level } from '../types';
import { useLab } from './LabContext';
import { byLevel } from './levels';
import { M, MathBlock } from './Math';

/**
 * "Round code": illustrative pseudocode for each phase of BeginnerRound. The round's active
 * phase is the only state; this panel highlights the matching block and asks the round to
 * show a phase when a block is selected. It never owns playback.
 * The code is the same at every level; the explanations give each level its own goal:
 * Beginner follows who acts and what is sent, Intermediate predicts what crosses the network,
 * Advanced compares aggregation rules and the returned rank.
 */

/**
 * The example layer for "Try a different rank" (Intermediate and Advanced). The same rank is
 * used for upload and download here, so both directions have the same size.
 */
export const ROUND_LAYER = { dIn: 1024, dOut: 1024, bytesPerParam: 2, defaultRank: 8 } as const;
const MAX_RANK = Math.min(ROUND_LAYER.dIn, ROUND_LAYER.dOut);
/** Bytes for one adapted weight matrix's A and B at rank r. */
const adapterBytes = (r: number) => r * (ROUND_LAYER.dIn + ROUND_LAYER.dOut) * ROUND_LAYER.bytesPerParam;
const rankLine = (r: number) => `rank = ${r}`;

function parseRankLine(line: string): { rank: number } | { error: string } {
  const m = /^\s*rank\s*=\s*(.*?)\s*$/.exec(line);
  if (!m) return { error: 'Keep the line in the form rank = <number>.' };
  if (!/^\d+$/.test(m[1]) || +m[1] < 1 || +m[1] > MAX_RANK) {
    return { error: `Rank must be a whole number from 1 to ${formatInt(MAX_RANK)} (the smaller layer dimension).` };
  }
  return { rank: +m[1] };
}

type Side = 'Client' | 'Server';
type Direction = 'Client → Server' | 'Server → Client';
interface Line {
  code: string;
  comment?: string;
  /** This line sends or receives over the network, in this direction. */
  net?: Direction;
}
type ByLevel<T> = { beginner: T; student: T; researcher: T };
interface Block {
  side: Side;
  lines: Line[];
  effect: ByLevel<ReactNode>;
}

const BLOCKS: Block[] = [
  {
    side: 'Client',
    lines: [
      { code: 'if first_round:', comment: 'setup only' },
      { code: '    base_model = receive_base_model()', net: 'Server → Client' },
      { code: '    adapter = receive(initial_adapter)', comment: 'A and B', net: 'Server → Client' },
      { code: 'else:' },
      { code: '    adapter = received_adapter', comment: 'from Step 5 of the last round' },
    ],
    effect: {
      beginner:
        'During setup, each client receives the same pretrained model and starting adapter. In later rounds, clients reuse the model and load the shared adapter from the previous round.',
      student: (
        <>
          At setup, each client downloads the base model and the initial <M tex="A" /> and <M tex="B" /> matrices. For each later round, it reuses the frozen base model
          and loads the shared <M tex="A" /> and <M tex="B" /> received in Step 5 of the previous round.
        </>
      ),
      researcher: (
        <>
          Setup sends <M tex="W_0" /> and the initial factors <M tex="A" /> and <M tex="B" /> once. Later rounds reuse <M tex="W_0" /> and the shared factors delivered in
          the previous round’s Step 5. Step 1 adds no network transfer after setup.
        </>
      ),
    },
  },
  {
    side: 'Client',
    lines: [{ code: 'freeze(base_model)' }, { code: 'adapter = train(base_model, adapter, local_data)', comment: 'updates A and B only' }],
    effect: {
      beginner: 'Each client uses its own data to train its copy of the adapter. The base model’s weights stay the same.',
      student: (
        <>
          Each client trains its own copy of <M tex="A" /> and <M tex="B" /> on local data. The base model is used during training, and its weights stay frozen.
        </>
      ),
      researcher: (
        <>
          Client <M tex="i" /> uses its local training loss to update only <M tex="A_i" /> and <M tex="B_i" />. The forward pass uses both the pretrained weights{' '}
          <M tex="W_0" /> and the LoRA update, while the optimizer leaves <M tex="W_0" /> fixed.
        </>
      ),
    },
  },
  {
    side: 'Client',
    lines: [{ code: 'send_to_server(adapter.A, adapter.B)', net: 'Client → Server' }, { code: '# local_data never leaves this client' }],
    effect: {
      beginner: 'Each client sends its trained adapter to the server. The base model and training data stay on the client during this upload.',
      student: (
        <>
          Each client uploads the two trained adapter matrices, <M tex="A" /> and <M tex="B" />. With the layer dimensions and bytes per parameter fixed, doubling the
          rank doubles the upload size.
        </>
      ),
      researcher: (
        <>
          Client <M tex="i" /> uploads <M tex="A_i" /> and <M tex="B_i" />. For one adapted weight matrix, the upload is{' '}
          <M tex="r_i(d_{\text{in}}+d_{\text{out}})b" /> bytes, where <M tex="r_i" /> is the client’s adapter rank and <M tex="b" /> is bytes per parameter.
        </>
      ),
    },
  },
  {
    side: 'Server',
    lines: [
      { code: 'client_adapters = receive_all()', net: 'Client → Server' },
      { code: 'global_adapter = aggregate(client_adapters)', comment: 'method chosen by the server' },
    ],
    effect: {
      beginner: 'The server combines the two locally trained adapters into one shared adapter.',
      student: (
        <>
          The server can average the clients’ <M tex="A" /> matrices and <M tex="B" /> matrices separately, then multiply the two averages. Another approach is to
          compute each client’s update <M tex="B_iA_i" /> first, then average those updates. These two approaches generally produce different model updates.
        </>
      ),
      researcher: (
        <>
          <code>aggregate</code> stands in for the server’s rule. Let <M tex="w_i \ge 0" /> be the aggregation weight for client <M tex="i" />, with the weights summing to 1: <M tex="\textstyle\sum_i w_i = 1" />.
        </>
      ),
    },
  },
  {
    side: 'Server',
    lines: [
      { code: 'for client in clients:' },
      { code: '    send(client, global_adapter.A, global_adapter.B)', net: 'Server → Client' },
      { code: '# used to start the next round' },
    ],
    effect: {
      beginner: 'The server sends the same shared adapter to every client. Each client uses it to start the next round.',
      student: (
        <>
          Each client starts the next round by replacing its locally trained <M tex="A" /> and <M tex="B" /> with the shared factors from the server.
        </>
      ),
      researcher: (
        <>
          Each client receives the shared adapter for the next round. For one adapted weight matrix, the download is{' '}
          <M tex="r_{\text{server}}(d_{\text{in}}+d_{\text{out}})b" /> bytes, where <M tex="r_{\text{server}}" /> is the rank of the returned adapter and{' '}
          <M tex="b" /> is bytes per parameter. With dimensions and precision fixed, a lower returned rank means fewer bytes.
        </>
      ),
    },
  },
];

function CodeLines({ lines }: { lines: Line[] }) {
  return (
    <pre>
      <code>
        {lines.map((l) => (
          <span key={l.code} className="lm-rc-line">
            {l.code}
            {l.comment && <span className="lm-rc-comment">{`  # ${l.comment}`}</span>}
            {l.net && <span className="lm-rc-net"> {l.net}</span>}
          </span>
        ))}
      </code>
    </pre>
  );
}

/** One transfer's size line, shown in Step 3 (upload) and Step 5 (download). */
function TransferSize({ kind, rank }: { kind: 'upload' | 'download'; rank: number }) {
  const bytes = adapterBytes(rank);
  return (
    <p className="small lm-rc-size" data-size={kind}>
      <strong>{kind === 'upload' ? 'Upload per client' : 'Download per client'}:</strong> {formatInt(rank)} × ({formatInt(ROUND_LAYER.dIn)} +{' '}
      {formatInt(ROUND_LAYER.dOut)}) × {ROUND_LAYER.bytesPerParam} bytes = <strong>{formatInt(bytes)} bytes</strong> ({formatBytes(bytes)})
    </p>
  );
}

function TryRank({ rank, prevRank, onApply, onReset }: { rank: number; prevRank: number | null; onApply: (r: number) => void; onReset: () => void }) {
  const id = useId();
  const [draft, setDraft] = useState(rankLine(rank));
  const [error, setError] = useState<string | null>(null);

  const apply = () => {
    const parsed = parseRankLine(draft);
    if ('error' in parsed) {
      setError(parsed.error);
      return;
    }
    setError(null);
    setDraft(rankLine(parsed.rank));
    onApply(parsed.rank);
  };
  const reset = () => {
    setDraft(rankLine(ROUND_LAYER.defaultRank));
    setError(null);
    onReset();
  };

  const before = prevRank === null ? null : adapterBytes(prevRank);
  const after = adapterBytes(rank);
  const ratio = before === null || before === 0 ? null : after / before;

  return (
    <section className="lm-rc-try" aria-labelledby={`${id}-h`}>
      <h4 id={`${id}-h`} className="lm-rc-try-title">
        Try a different rank
      </h4>
      <p className="small">Change the number after rank =, then click Apply rank. Check Step 3 for the upload and Step 5 for the download.</p>
      {/* Input, Apply and Reset share one row when there is room; on narrow cards the input gets its own row. */}
      <div className="lm-rc-rank-row">
        <input
          className="lm-dev-editor lm-rc-rank-input"
          value={draft}
          spellCheck={false}
          autoComplete="off"
          aria-label="Rank line"
          aria-invalid={error !== null}
          aria-describedby={`${id}-note${error ? ` ${id}-err` : ''}`}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') apply();
          }}
        />
        <button type="button" className="btn btn-primary" onClick={apply}>
          Apply rank
        </button>
        <button type="button" className="btn btn-secondary" onClick={reset}>
          Reset rank
        </button>
      </div>
      {error && (
        <p id={`${id}-err`} className="lm-dev-errors" role="alert">
          {error} Still using rank {formatInt(rank)}.
        </p>
      )}
      <p id={`${id}-note`} className="small muted">
        Applied: rank {formatInt(rank)}. Example layer {formatInt(ROUND_LAYER.dOut)} × {formatInt(ROUND_LAYER.dIn)}, {ROUND_LAYER.bytesPerParam} bytes per parameter
        (16-bit). This example uses the same rank for the upload and the download.
      </p>
      {prevRank !== null && before !== null && (
        <p className="small lm-rc-compare" data-compare>
          <strong>
            Rank {formatInt(prevRank)} → {formatInt(rank)}:
          </strong>{' '}
          upload and download per client each go from {formatInt(before)} to {formatInt(after)} bytes
          {ratio === null || ratio === 1 ? ' (no change).' : ` (${ratio > 1 ? `${formatNumberShort(ratio)}× larger` : `${formatNumberShort(1 / ratio)}× smaller`}).`}
        </p>
      )}
    </section>
  );
}

const formatNumberShort = (v: number) => (Number.isInteger(v) ? String(v) : v.toFixed(2).replace(/0+$/, ''));

export function RoundCode({
  index,
  titles,
  onSelect,
  rank,
  prevRank,
  onApplyRank,
  onResetRank,
}: {
  index: number;
  titles: string[];
  onSelect: (i: number) => void;
  rank: number;
  prevRank: number | null;
  onApplyRank: (r: number) => void;
  onResetRank: () => void;
}) {
  const { level, setPage } = useLab();
  const lvl: Level = level ?? 'beginner';
  const tryRank = lvl !== 'beginner';

  const link = (label: string, page: 2 | 3) => (
    <button
      type="button"
      className="btn btn-ghost lm-link-btn"
      onClick={(e) => {
        e.stopPropagation();
        setPage(page);
      }}
    >
      {label}
    </button>
  );

  const step4Extra = byLevel<ReactNode>(lvl, {
    beginner: <p className="small lm-rc-note">See the different ways a server can combine adapters in {link('Compare FedIT, FLoRA, FFA-LoRA, and FLoRIST methods →', 2)}</p>,
    student: <p className="small lm-rc-note">Try both in {link('Compare FedIT, FLoRA, FFA-LoRA, and FLoRIST methods →', 2)}</p>,
    researcher: (
      <>
        <div className="lm-rc-eqs">
          <figure>
            <figcaption className="small">Average factors, then multiply</figcaption>
            <MathBlock tex={String.raw`\Big(\sum_i w_i B_i\Big)\Big(\sum_i w_i A_i\Big)`} />
          </figure>
          <figure>
            <figcaption className="small">Multiply first, then average updates</figcaption>
            <MathBlock tex={String.raw`\sum_i w_i\, B_i A_i`} />
          </figure>
        </div>
        <p className="small lm-rc-note">
          Expanding the first product shows why they differ:
        </p>
        <MathBlock tex={String.raw`\Big(\sum_i w_i B_i\Big)\Big(\sum_j w_j A_j\Big) = \sum_i w_i^2\, B_i A_i + \sum_{i \neq j} w_i w_j\, B_i A_j`} />
        <p className="small lm-rc-note">
          Averaging factors first gives each client’s own update <M tex="B_iA_i" /> weight <M tex="w_i^2" /> and adds terms <M tex="B_iA_j" /> that pair factors from
          different clients. Averaging updates gives each <M tex="B_iA_i" /> weight <M tex="w_i" /> and produces no cross-client terms.
        </p>
        <p className="small lm-rc-note">This comparison uses the same adapter rank and LoRA scaling factor for all clients.</p>
      </>
    ),
  });

  return (
    <details className="card lm-dev lm-rc">
      <summary>
        <span className="lm-rc-summary">
          Round code <span className="lm-dev-tag">Illustrative pseudocode</span>
        </span>
        <ChevronIcon className="chevron" />
      </summary>
      <div className="lm-dev-body">
        <p className="small muted">Follow the highlighted code as the round plays. Select a step to pause and see its outcome.</p>
        {lvl === 'beginner' && (
          <p className="small lm-rc-goal">
            An <strong>adapter</strong> is two small matrices, A and B, that work together to adjust the model. For each step, notice who acts, what changes,
            and what gets sent.
          </p>
        )}
        {lvl === 'student' && (
          <p className="small lm-rc-goal">
            <strong>Predict first:</strong> what crosses the network in Step 3, and what comes back in Step 5? Then select those steps to check.
          </p>
        )}
        {lvl === 'researcher' && (
          <p className="small lm-rc-goal">
            <strong>Goal:</strong> compare two aggregation rules in Step 4, then see how the returned adapter’s rank sets the download in Step 5.
          </p>
        )}
        {tryRank && <TryRank rank={rank} prevRank={prevRank} onApply={onApplyRank} onReset={onResetRank} />}
        <ol className="lm-rc-blocks">
          {BLOCKS.map((b, i) => {
            const current = i === index;
            return (
              <li key={titles[i]} className="lm-rc-block" data-current={current} onClick={() => onSelect(i)}>
                <div className="lm-rc-head">
                  <button
                    type="button"
                    className="lm-rc-title"
                    aria-current={current ? 'step' : undefined}
                    onClick={(e) => {
                      e.stopPropagation();
                      onSelect(i);
                    }}
                  >
                    Step {i + 1} · {titles[i]}
                  </button>
                  <span className="lm-rc-side" data-side={b.side}>
                    {b.side}
                  </span>
                </div>
                <p className="small lm-rc-effect">{byLevel(lvl, b.effect)}</p>
                {i === 3 && lvl === 'researcher' && step4Extra}
                <CodeLines lines={b.lines} />
                {tryRank && i === 2 && <TransferSize kind="upload" rank={rank} />}
                {tryRank && i === 4 && <TransferSize kind="download" rank={rank} />}
                {i === 3 && lvl !== 'researcher' && step4Extra}
              </li>
            );
          })}
        </ol>
        {lvl === 'researcher' && (
          <p className="small lm-rc-next">
            Next: test the distinction in {link('Compare FedIT, FLoRA, FFA-LoRA, and FLoRIST methods →', 2)}, then use {link('Design a FLoRIST rank-selection rule →', 3)} to explore how the returned adapter’s rank
            affects download size.
          </p>
        )}
      </div>
    </details>
  );
}
