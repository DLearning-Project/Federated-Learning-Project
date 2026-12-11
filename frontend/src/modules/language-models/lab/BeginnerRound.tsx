import { useEffect, useId, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';

import { Card } from '../../../components/Card';
import { formatInt } from '../../../components/format';
import { useLab } from './LabContext';
import { PlaybackControls, phaseAt as timelinePhase, useTimeline } from './playback';
import { ROUND_LAYER, RoundCode } from './RoundCode';

/**
 * Beginner walkthrough of one federated LoRA round as a single continuous animation.
 * The server and both clients never move; only the model and the LoRA adapters
 * being exchanged are animated. It starts once, when most of the diagram is visible,
 * and stops after the shared adapter reaches both clients. Playback runs at 1× or 2×.
 * With prefers-reduced-motion, the same five phases are shown as static frames with
 * highlighted arrows and manual Previous / Next controls.
 */

type Arrow = 'down' | 'up' | null;

interface Phase {
  title: string;
  caption: string;
  arrow: Arrow;
}

const PHASES: Phase[] = [
  {
    title: 'Start the round',
    caption:
      'During setup, both clients receive the same pretrained base model and a starting adapter. In later rounds, they reuse the base model and start with the shared adapter received at the end of the previous round. The base model stays frozen during local training.',
    arrow: 'down',
  },
  {
    title: 'Train locally',
    caption: 'Each client uses its own local data to train only its LoRA adapter.',
    arrow: null,
  },
  {
    title: 'Upload adapters',
    caption: 'Each client sends a copy of its trained adapter to the server. Its local data stays on the client.',
    arrow: 'up',
  },
  {
    title: 'Combine client adapters',
    caption: 'The server combines both clients’ adapter updates into one shared adapter.',
    arrow: null,
  },
  {
    title: 'Send back the shared adapter',
    caption: 'The server sends a copy of the shared adapter to each client. Both clients can start the next round from the same adapter.',
    arrow: 'down',
  },
];

// Timing: a short pause as the caption appears, then the motion, then time to finish reading.
const MOTION_DELAY = 400;
const MOTION_MS = 1800;
const MS_PER_WORD = 330; // roughly 180 words per minute
const MIN_PHASE_MS = 6500;

const DURATIONS = PHASES.map((p) => Math.max(MIN_PHASE_MS, MOTION_DELAY + MOTION_MS + p.caption.split(/\s+/).length * MS_PER_WORD));
const STARTS = DURATIONS.map((_, i) => DURATIONS.slice(0, i).reduce((a, b) => a + b, 0));
const TOTAL = DURATIONS.reduce((a, b) => a + b, 0);

// Geometry (SVG user units).
const CLIENT_CX = [110, 330];
const CLIENT_HALF_W = 105;
const CLIENT_TOP = 214;
export const CHIP_H = 28;
const ROW_Y = 306; // client chip row
const SERVER_BOTTOM = 132;
const SERVER_ROW_Y = 96; // server chip row
const SERVER_C = 220;
const LANDING = [136, 304]; // where uploaded adapters wait in the server
const modelX = (cx: number) => cx - 56;
const slotX = (cx: number) => cx + 36;
// Type sizes matched to the WhyAdapter diagram (viewBox 464 wide; this one is 440). Both
// render at the same width, so each size is scaled by 440 / 464 to look identical on screen.
const TYPE_MATCH = 440 / 464;
const FONT = {
  title: 17 * TYPE_MATCH, // "Server", "Client 1" (WhyAdapter: "Server", "Client")
  support: 15 * TYPE_MATCH, // "Combines adapters", "Private local data" (WhyAdapter: dims, status)
  chip: 17 * TYPE_MATCH, // chip captions (WhyAdapter chips use 17)
};
const MATRIX_CENTER_Y = -8.5; // center of the matrix shapes relative to their caption anchor
const PAIR_HALF = 46; // half the distance between the model and adapter chips

const clamp01 = (v: number) => Math.min(1, Math.max(0, v));
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
const phaseAt = (elapsed: number) => timelinePhase(elapsed, STARTS, MOTION_DELAY, MOTION_MS);

// blank = starting adapter, trained = a client's adapter, kept = the muted copy a client
// keeps while its trained adapter is uploaded, shared = the combined adapter.
type ChipKind = 'model' | 'blank' | 'trained' | 'kept' | 'shared';

const CHIP_W: Record<Exclude<ChipKind, 'shared'>, number> = { model: 62, blank: 80, trained: 80, kept: 80 };
const CHIP_LABEL: Record<Exclude<ChipKind, 'shared'>, string> = { model: 'Model', blank: 'Adapter', trained: 'Adapter', kept: 'Adapter' };
const CHIP_FILL: Record<Exclude<ChipKind, 'shared'>, string> = {
  model: 'var(--color-surface)',
  blank: 'var(--color-subtle)',
  trained: 'var(--color-yellow)',
  kept: 'var(--color-yellow)',
};

/** Model / adapter chip; also used by WhyAdapter so both animations show the same adapter. */
export function Chip({ kind, x, y, opacity = 1, showMatrices = false, matrixLabel = 'B × A adapter', wrapMatrixLabel = false, fontSize = 17 }: { kind: ChipKind; x: number; y: number; opacity?: number; showMatrices?: boolean; matrixLabel?: string; wrapMatrixLabel?: boolean; fontSize?: number }) {
  if (kind === 'shared' || (showMatrices && kind !== 'model')) {
    const fill = kind === 'shared' ? 'var(--color-orange)' : CHIP_FILL[kind];
    const kept = kind === 'kept';
    return (
      <g transform={`translate(${x} ${y})`} opacity={opacity}>
        <g fill={fill} fillOpacity={kept ? 0.3 : 1}
          stroke={kept ? 'var(--color-chart-gray)' : 'var(--color-ink)'}
          strokeWidth={1.5} strokeDasharray={kind === 'blank' ? '3 2' : undefined}>
          <rect x={-19} y={-19} width={7} height={21} rx={1.5} />
          <rect x={-8} y={-12} width={26} height={7} rx={1.5} />
        </g>
        <text x={0} y={22} textAnchor="middle" fontSize={fontSize} fontWeight={600}>
          {wrapMatrixLabel ? (
            <>
              <tspan x={0}>Shared</tspan>
              <tspan x={0} dy={fontSize * 1.06}>B × A adapter</tspan>
            </>
          ) : matrixLabel}
        </text>
      </g>
    );
  }

  const w = CHIP_W[kind];
  const left = x - w / 2;
  const top = y - CHIP_H / 2;
  const kept = kind === 'kept';
  return (
    <g opacity={opacity}>
      <rect x={left} y={top} width={w} height={CHIP_H} rx={6} fill="var(--color-subtle)" stroke="none" />
      <rect
        x={left}
        y={top}
        width={w}
        height={CHIP_H}
        rx={6}
        fill={CHIP_FILL[kind]}
        fillOpacity={kept ? 0.3 : 1}
        stroke={kept ? 'var(--color-chart-gray)' : 'var(--color-ink)'}
        strokeWidth={1.5}
        strokeDasharray={kind === 'blank' ? '3 2' : undefined}
      />
      <text x={x} y={y + 6} textAnchor="middle" fontSize={fontSize} fontWeight={kept ? 500 : 600} className={kept ? 'label-muted' : undefined}>
        {CHIP_LABEL[kind]}
      </text>
    </g>
  );
}

/** The moving (and resting) model / adapter chips for one moment of the round. */
function Tokens({ index, u }: { index: number; u: number }) {
  return (
    <g>
      {CLIENT_CX.map((cx, i) => {
        const mx = modelX(cx);
        const sx = slotX(cx);
        switch (index) {
          case 0: {
            // Model + starting adapter travel together from the server down to the client.
            const dx = lerp(SERVER_C - PAIR_HALF, mx, u) - mx;
            const y = lerp(SERVER_ROW_Y, ROW_Y, u);
            return (
              <g key={cx} transform={`translate(${dx} 0)`}>
                <Chip fontSize={FONT.chip} kind="model" x={mx} y={y + MATRIX_CENTER_Y} />
                <Chip fontSize={FONT.chip} showMatrices kind="blank" x={sx} y={y} />
              </g>
            );
          }
          case 1:
            // The adapter fills in as the client trains it.
            return (
              <g key={cx}>
                <Chip fontSize={FONT.chip} kind="model" x={mx} y={ROW_Y + MATRIX_CENTER_Y} />
                <Chip fontSize={FONT.chip} showMatrices kind="blank" x={sx} y={ROW_Y} opacity={1 - u} />
                <Chip fontSize={FONT.chip} showMatrices kind="trained" x={sx} y={ROW_Y} opacity={u} />
              </g>
            );
          case 2:
            // A muted copy stays on the client while a bright copy travels up.
            return (
              <g key={cx}>
                <Chip fontSize={FONT.chip} kind="model" x={mx} y={ROW_Y + MATRIX_CENTER_Y} />
                <Chip fontSize={FONT.chip} showMatrices kind="kept" x={sx} y={ROW_Y} />
                <Chip fontSize={FONT.chip} showMatrices kind="trained" x={lerp(sx, LANDING[i], u)} y={lerp(ROW_Y, SERVER_ROW_Y, u)} />
              </g>
            );
          case 3: {
            const merge = clamp01((u - 0.6) / 0.4);
            return (
              <g key={cx}>
                <Chip fontSize={FONT.chip} kind="model" x={mx} y={ROW_Y + MATRIX_CENTER_Y} />
                <Chip fontSize={FONT.chip} showMatrices kind="kept" x={sx} y={ROW_Y} />
                <Chip fontSize={FONT.chip} showMatrices kind="trained" x={lerp(LANDING[i], SERVER_C, u)} y={SERVER_ROW_Y} opacity={1 - merge} />
                {i === 0 && <Chip fontSize={FONT.chip} kind="shared" x={SERVER_C} y={SERVER_ROW_Y} opacity={merge} matrixLabel="Shared B × A adapter" />}
              </g>
            );
          }
          default:
            return (
              <g key={cx}>
                <Chip fontSize={FONT.chip} kind="model" x={mx} y={ROW_Y + MATRIX_CENTER_Y} />
                {/* The muted copy is replaced as the shared adapter lands on it. */}
                <Chip fontSize={FONT.chip} showMatrices kind="kept" x={sx} y={ROW_Y} opacity={1 - clamp01((u - 0.85) / 0.15)} />
                {i === 0 && <Chip fontSize={FONT.chip} kind="shared" x={SERVER_C} y={SERVER_ROW_Y} matrixLabel="Shared B × A adapter" />}
                <Chip fontSize={FONT.chip} kind="shared" wrapMatrixLabel x={lerp(SERVER_C, sx, u)} y={lerp(SERVER_ROW_Y, ROW_Y, u)} opacity={clamp01(u * 5)} />
              </g>
            );
        }
      })}
    </g>
  );
}

/** Extra height for the adapter-shape line shown under the clients when a rank is set. */
const RANK_LINE_H = 28;

function RoundDiagram({ index, u, title, rank }: { index: number; u: number; title: string; rank: number | null }) {
  const id = useId().replace(/:/g, '');
  const arrow = PHASES[index].arrow;
  const ink = 'var(--color-ink)';
  const faded = 'var(--color-chart-light)';
  const accent = 'var(--color-orange)';
  const serverOn = index === 3;
  const dataOn = index === 1;

  return (
    <svg className="chart" viewBox={`0 0 440 ${366 + (rank === null ? 0 : RANK_LINE_H)}`} role="img" aria-labelledby={`${id}-t`}>
      <title id={`${id}-t`}>{title}</title>
      <defs>
        {[
          ['on', accent],
          ['off', faded],
          ['ink', ink],
        ].map(([k, c]) => (
          <marker key={k} id={`${id}-arrow-${k}`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 10 5 0 10z" fill={c} />
          </marker>
        ))}
      </defs>

      {/* Server (fixed) */}
      <rect x={40} y={12} width={360} height={SERVER_BOTTOM - 12} rx={14} fill="var(--color-surface)" stroke={serverOn ? ink : faded} strokeWidth={serverOn ? 2 : 1.5} />
      {serverOn && <rect x={120} y={SERVER_BOTTOM - 4} width={200} height={4} rx={2} fill="var(--color-yellow)" />}
      <text x={SERVER_C} y={42} textAnchor="middle" fontSize={FONT.title} fontWeight={600}>
        Server
      </text>
      <text x={SERVER_C} y={64} textAnchor="middle" fontSize={FONT.support} className="label-muted">
        Combines adapters
      </text>

      {/* Arrows (fixed; highlighted for the current phase) */}
      {CLIENT_CX.map((cx, i) => {
        const side = i === 0 ? -1 : 1;
        const up = arrow === 'up';
        const down = arrow === 'down';
        return (
          <g key={cx}>
            <line
              x1={cx + side * 20}
              y1={CLIENT_TOP - 6}
              x2={SERVER_C + side * 74}
              y2={SERVER_BOTTOM + 8}
              stroke={up ? accent : faded}
              strokeWidth={up ? 3 : 1.5}
              markerEnd={`url(#${id}-arrow-${up ? 'on' : 'off'})`}
            />
            <line
              x1={SERVER_C + side * 52}
              y1={SERVER_BOTTOM + 8}
              x2={cx - side * 2}
              y2={CLIENT_TOP - 6}
              stroke={down ? ink : faded}
              strokeWidth={down ? 3 : 1.5}
              strokeDasharray={down ? undefined : '4 4'}
              markerEnd={`url(#${id}-arrow-${down ? 'ink' : 'off'})`}
            />
          </g>
        );
      })}

      {/* Clients (fixed) */}
      {CLIENT_CX.map((cx, i) => (
        <g key={cx}>
          <rect
            x={cx - CLIENT_HALF_W}
            y={CLIENT_TOP}
            width={CLIENT_HALF_W * 2}
            height={146}
            rx={14}
            fill="var(--color-surface)"
            stroke={index === 1 ? ink : faded}
            strokeWidth={index === 1 ? 2 : 1.5}
          />
          <text x={cx} y={CLIENT_TOP + 26} textAnchor="middle" fontSize={FONT.title} fontWeight={600}>
            Client {i + 1}
          </text>
          {/* Local data: stationary, never leaves the client */}
          <g opacity={dataOn ? 1 : 0.55}>
            <ellipse cx={cx - 75} cy={CLIENT_TOP + 42} rx={9} ry={3} fill="none" stroke={ink} strokeWidth={1.5} />
            <path d={`M${cx - 84} ${CLIENT_TOP + 42}v15a9 3 0 0 0 18 0v-15`} fill="none" stroke={ink} strokeWidth={1.5} />
            {dataOn && <circle cx={cx - 75} cy={CLIENT_TOP + 51} r={3} fill="var(--color-orange)" />}
          </g>
          <text x={cx - 59} y={CLIENT_TOP + 56} fontSize={FONT.support} fontWeight={600} className="label-muted">
            Private local data
          </text>
        </g>
      ))}

      <Tokens index={index} u={u} />

      {rank !== null && (
        <text x={SERVER_C} y={366 + RANK_LINE_H - 8} textAnchor="middle" fontSize={FONT.support} fontWeight={600} data-rank-line>
          Rank {formatInt(rank)} adapter · A {formatInt(rank)} × {formatInt(ROUND_LAYER.dIn)} · B {formatInt(ROUND_LAYER.dOut)} × {formatInt(rank)}
        </text>
      )}
    </svg>
  );
}

/**
 * The round animation card. Its Round code card is rendered into `codeSlot` (a full-width slot
 * the page places below both animation cards) through a portal, so both still read the same
 * active phase and the code highlight can never drift from the diagram.
 */
export function BeginnerRound({ title, subtitle, codeSlot }: { title: ReactNode; subtitle?: ReactNode; codeSlot: HTMLElement | null }) {
  const t = useTimeline('lm-beginner-round', TOTAL, 1);
  const [manualIndex, setManualIndex] = useState(0);
  const { level } = useLab();
  // "Try a different rank" (Round code, Intermediate and Advanced): the applied rank and the one before it.
  const rankActive = level === 'student' || level === 'researcher';
  const [rank, setRank] = useState<number>(ROUND_LAYER.defaultRank);
  const [prevRank, setPrevRank] = useState<number | null>(null);

  const auto = phaseAt(t.elapsed);
  const index = t.reduced ? manualIndex : auto.index;
  const u = t.reduced ? 1 : auto.u;
  const phase = PHASES[index];

  // Switching to reduced motion mid-round keeps the current phase.
  useEffect(() => {
    if (t.reduced) setManualIndex(phaseAt(t.elapsed).index);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [t.reduced]);

  // Round code: show the chosen phase's completed frame, paused (or that frame in reduced motion).
  const inspectPhase = (i: number) => {
    if (t.reduced) setManualIndex(i);
    else t.inspect(STARTS[i] + MOTION_DELAY + MOTION_MS);
  };

  const applyRank = (r: number) => {
    setPrevRank(rank);
    setRank(r);
    inspectPhase(0);
  };
  const resetRank = () => {
    setRank(ROUND_LAYER.defaultRank);
    setPrevRank(null);
  };
  const shownRank = rankActive ? rank : null;

  const stepLabel = (i: number) => `Step ${i + 1} of ${PHASES.length} · ${PHASES[i].title}`;
  const label = stepLabel(index);

  return (
    <>
      <Card title={title} subtitle={subtitle}>
        <div className="lm-round">
          <div ref={t.targetRef} className="lm-round-figure">
            <div className="lm-round-step lm-round-stack" aria-hidden>
              {PHASES.map((p, i) => (
                <p key={p.title} className={i === index ? 'current' : undefined}>
                  {stepLabel(i)}
                </p>
              ))}
            </div>
            <RoundDiagram
              index={index}
              u={u}
              rank={shownRank}
              title={`One round of federated training. ${label}${shownRank === null ? '' : `. Rank ${shownRank} adapter: A is ${shownRank} by ${ROUND_LAYER.dIn}, B is ${ROUND_LAYER.dOut} by ${shownRank}.`}`}
            />
            <div className="lm-round-caption lm-round-stack" aria-hidden>
              {PHASES.map((p, i) => (
                <p key={p.title} className={i === index ? 'current' : undefined}>
                  {p.caption}
                </p>
              ))}
            </div>
            <p className="visually-hidden" aria-live="polite">
              {label}. {phase.caption}
            </p>
          </div>

          <ol className="lm-round-dots" aria-hidden>
            {PHASES.map((p, i) => (
              <li key={p.title} className={i < index ? 'done' : i === index ? 'current' : undefined} />
            ))}
          </ol>

          <PlaybackControls t={t} index={index} count={PHASES.length} onStep={setManualIndex} />
        </div>
      </Card>
      {codeSlot && createPortal(
          <RoundCode
            index={index}
            titles={PHASES.map((p) => p.title)}
            onSelect={inspectPhase}
            rank={rank}
            prevRank={prevRank}
            onApplyRank={applyRank}
            onResetRank={resetRank}
          />,
          codeSlot,
        )}
    </>
  );
}
