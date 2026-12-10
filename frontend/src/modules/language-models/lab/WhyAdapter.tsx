import { useEffect, useId, useState } from 'react';
import { formatBytes, formatInt, formatNumber } from '../../../components/format';
import { Chip } from './BeginnerRound';
import { loraLayerCounts } from './loraMath';
import { PlaybackControls, phaseAt as timelinePhase, useTimeline } from './playback';

/**
 * Beginner animation: why each client trains (and uploads) a small LoRA adapter instead
 * of the full weight matrix. Three scenes on one example layer, about 15 s at 1×.
 * Numbers come from the calculator's formulas (loraMath) and byte formatting.
 */

// The slides' example: one 1,024 × 1,024 layer, rank 8, fp16/bf16.
const EXAMPLE = { d_in: 1024, d_out: 1024, rank: 8, bytes_per_param: 2 } as const;
const COUNTS = loraLayerCounts(EXAMPLE);
const FULL_BYTES = formatBytes(COUNTS.full_update_bytes); // 2.1 MB
const ADAPTER_BYTES = formatBytes(COUNTS.per_client_update_bytes); // 32.8 kB
const RATIO = `${formatNumber(COUNTS.savings_ratio, 1)}×`; // 64×
const RATIO_TEXT = `The full layer uploads ${RATIO} as much data.`;
const W_DIMS = `${formatInt(EXAMPLE.d_out)} × ${formatInt(EXAMPLE.d_in)}`;
const B_DIMS = `${formatInt(EXAMPLE.d_out)} × ${formatInt(EXAMPLE.rank)}`;
const A_DIMS = `${formatInt(EXAMPLE.rank)} × ${formatInt(EXAMPLE.d_in)}`;
const RESULT_NOTE = `One ${W_DIMS} layer · rank ${formatInt(EXAMPLE.rank)} · per client per round · fp16/bf16, ${EXAMPLE.bytes_per_param} bytes per parameter`;

const SCENES = [
  {
    title: 'Full fine-tuning',
    caption: 'Full fine-tuning trains the whole weight matrix W for this layer. Each client sends a copy of the updated W to the server.',
  },
  {
    title: 'LoRA fine-tuning',
    caption: 'LoRA keeps the original weights frozen and trains two small matrices, A and B, to adapt the model.',
  },
  {
    title: 'Compare communication costs',
    caption: 'Each client uploads only its trained adapter.',
  },
];

const DURATIONS = [5500, 5500, 4000]; // 15 s at 1×; the last scene then holds
const STARTS = DURATIONS.map((_, i) => DURATIONS.slice(0, i).reduce((a, b) => a + b, 0));
const TOTAL = DURATIONS.reduce((a, b) => a + b, 0);
const MOTION_DELAY = 400;
const MOTION_MS = 1800;
const REVEALED = MOTION_DELAY + MOTION_MS; // offset into a scene where its motion is complete

// Geometry (SVG user units). W is drawn S × S; A and B use the true rank / dimension
// ratio but never thinner than MIN_T, so they stay readable.
const S = 140;
const MIN_T = 8;
const T = Math.max(MIN_T, (S * EXAMPLE.rank) / EXAMPLE.d_in);
const WX = 40;
const WY = 84;
const AY = WY - 12 - T;
const BX = WX + S + 12;
const KEPT = { x: 218, y: 258 }; // adapter chip on the client
const SERVER = { x: 318, y: 196, w: 138, h: 98 };
const SERVER_SLOT = { x: SERVER.x + SERVER.w / 2, y: 258 };

const clamp01 = (v: number) => Math.min(1, Math.max(0, v));
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
const sceneAt = (elapsed: number) => timelinePhase(elapsed, STARTS, MOTION_DELAY, MOTION_MS);

function WhyDiagram({ index, u, title }: { index: number; u: number; title: string }) {
  const id = useId().replace(/:/g, '');
  const ink = 'var(--color-ink)';
  const faded = 'var(--color-chart-light)';

  // Scene 1: W lights up as fully trainable. Scene 2+: W turns frozen, then B and A grow.
  const highlight = index === 0 ? u : 0;
  const frozen = index === 0 ? 0 : index === 1 ? clamp01(u / 0.35) : 1;
  const grow = index === 0 ? 0 : index === 1 ? clamp01((u - 0.3) / 0.7) : 1;
  const wStatus = index === 0 ? 'All trainable' : index === 1 ? 'Frozen' : 'Stays on client';
  const fullUpload = index === 0;
  const adapterUpload = index === 2;
  const upload = fullUpload || adapterUpload;
  const transfer = clamp01((u - 0.35) / 0.65);
  const fullSize = lerp(S, 46, transfer);

  return (
    <svg className="chart" viewBox="0 0 464 300" role="img" aria-labelledby={`${id}-t`}>
      <title id={`${id}-t`}>{title}</title>
      <defs>
        <marker id={`${id}-arrow`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0 0 10 5 0 10z" fill={upload ? 'var(--color-orange)' : faded} />
        </marker>
      </defs>

      {/* Client (fixed) */}
      <rect x={10} y={10} width={280} height={284} rx={14} fill="var(--color-surface)" stroke={faded} strokeWidth={1.5} />
      <text x={24} y={34} fontSize={17} fontWeight={600}>
        Client
      </text>

      {/* W: same place in every scene */}
      <rect x={WX} y={WY} width={S} height={S} rx={4} fill="var(--color-surface)" />
      <rect x={WX} y={WY} width={S} height={S} rx={4} fill="var(--color-border)" fillOpacity={frozen} />
      <rect x={WX} y={WY} width={S} height={S} rx={4} fill="var(--color-yellow)" fillOpacity={0.5 * highlight} />
      <rect
        x={WX}
        y={WY}
        width={S}
        height={S}
        rx={4}
        fill="none"
        stroke={highlight > 0 ? 'var(--color-orange)' : 'var(--color-chart-gray)'}
        strokeWidth={highlight > 0 ? 2.5 : 1.5}
      />
      <text x={WX + S / 2} y={WY + 52} textAnchor="middle" fontSize={24} fontWeight={600}>
        W
      </text>
      <text x={WX + S / 2} y={WY + 78} textAnchor="middle" fontSize={15}>
        {W_DIMS}
      </text>
      <text x={WX + S / 2} y={WY + 104} textAnchor="middle" fontSize={15} fontWeight={600} className={index === 0 ? undefined : 'label-muted'}>
        {wStatus}
      </text>

      {/* A (r × d_in) above W, B (d_out × r) beside it: the trained LoRA factors */}
      {grow > 0 && (
        <g>
          <rect x={WX} y={AY} width={S * grow} height={T} rx={2} fill="var(--color-yellow)" stroke={ink} strokeWidth={1.25} />
          <rect x={BX} y={WY} width={T} height={S * grow} rx={2} fill="var(--color-yellow)" stroke={ink} strokeWidth={1.25} />
          <g opacity={grow}>
            <text x={WX + S / 2} y={AY - 8} textAnchor="middle" fontSize={15}>
              <tspan fontWeight={600}>A</tspan> · {A_DIMS}
            </text>
            <text x={BX + T + 8} y={WY + S / 2 - 4} fontSize={17} fontWeight={600}>
              B
            </text>
            <text x={BX + T + 8} y={WY + S / 2 + 16} fontSize={15}>
              {B_DIMS}
            </text>
          </g>
        </g>
      )}

      {/* Server (fixed; in focus for the upload scene) */}
      <g opacity={upload ? 1 : 0.4}>
        <rect x={SERVER.x} y={SERVER.y} width={SERVER.w} height={SERVER.h} rx={14} fill="var(--color-surface)" stroke={upload ? ink : faded} strokeWidth={upload ? 2 : 1.5} />
        <text x={SERVER.x + SERVER.w / 2} y={SERVER.y + 26} textAnchor="middle" fontSize={17} fontWeight={600}>
          Server
        </text>
      </g>
      <line
        x1={fullUpload ? WX + S + 8 : KEPT.x + 44}
        y1={fullUpload ? WY + S / 2 : KEPT.y - 8.5}
        x2={SERVER.x - 4}
        y2={fullUpload ? SERVER_SLOT.y : KEPT.y - 8.5}
        stroke={upload ? 'var(--color-orange)' : faded}
        strokeWidth={upload ? 3 : 1.5}
        strokeDasharray={upload ? undefined : '4 4'}
        markerEnd={`url(#${id}-arrow)`}
      />

      {fullUpload && transfer > 0 && (
        <g transform={`translate(${lerp(WX + S / 2, SERVER_SLOT.x, transfer)} ${lerp(WY + S / 2, SERVER_SLOT.y, transfer)})`}>
          <rect x={-fullSize / 2} y={-fullSize / 2} width={fullSize} height={fullSize} rx={4}
            fill="var(--color-yellow)" stroke="var(--color-orange)" strokeWidth={2} />
          <text y={6} textAnchor="middle" fontSize={19} fontWeight={600}>W</text>
        </g>
      )}

      {/* Upload: a muted copy stays on the client, a bright copy travels to the server */}
      {adapterUpload && (
        <>
          <Chip showMatrices kind="kept" x={KEPT.x} y={KEPT.y} />
          <Chip showMatrices kind="trained" x={lerp(KEPT.x, SERVER_SLOT.x, u)} y={lerp(KEPT.y, SERVER_SLOT.y, u)} />
        </>
      )}
    </svg>
  );
}

export function WhyAdapter() {
  const t = useTimeline('lm-why-adapter', TOTAL, 0);
  const [manualIndex, setManualIndex] = useState(0);

  const auto = sceneAt(t.elapsed);
  const index = t.reduced ? manualIndex : auto.index;
  const u = t.reduced ? 1 : auto.u;
  const showResult = index === 2 && u >= 1;
  const scene = SCENES[index];

  useEffect(() => {
    if (t.reduced) setManualIndex(sceneAt(t.elapsed).index);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [t.reduced]);

  // Choosing a scene: while playing, continue from its start; otherwise show it fully drawn.
  const select = (i: number) => {
    if (t.reduced) setManualIndex(i);
    else t.seek(STARTS[i] + (t.playing ? 0 : REVEALED));
  };

  const label = `Scene ${index + 1} of ${SCENES.length} · ${scene.title}`;
  const resultText = `Full-layer upload: ${FULL_BYTES}. LoRA adapter upload: ${ADAPTER_BYTES}. ${RATIO_TEXT} ${RESULT_NOTE}.`;

  return (
    <div className="lm-round">
      <ol className="steps lm-why-steps" aria-label="Scenes">
        {SCENES.map((s, i) => (
          <li key={s.title}>
            <button
              type="button"
              className={`step-btn ${i < index ? 'done' : ''}`}
              aria-current={i === index ? 'step' : undefined}
              onClick={() => select(i)}
            >
              <span className="step-num">{i + 1}</span>
              {s.title}
            </button>
          </li>
        ))}
      </ol>

      <div ref={t.targetRef} className="lm-round-figure">
        <WhyDiagram index={index} u={u} title={`Full Fine-tuning vs. LoRA fine tuning ${label}`} />
        <div className="lm-round-caption lm-round-stack" aria-hidden>
          {SCENES.map((s, i) => (
            <div key={s.title} className={i === index ? 'current' : undefined}>
              <p>{s.caption}</p>
              {i === 2 && (
                <div className={`lm-why-result ${showResult ? 'shown' : ''}`}>
                  <dl className="lm-why-sizes">
                    <div>
                      <dt>Full-layer upload</dt>
                      <dd>{FULL_BYTES}</dd>
                    </div>
                    <div className="lm-why-adapter-row">
                      <dt>LoRA adapter upload</dt>
                      <dd>{ADAPTER_BYTES}</dd>
                    </div>
                  </dl>
                  <p className="lm-why-ratio">{RATIO_TEXT}</p>
                  <p className="lm-why-note">{RESULT_NOTE}</p>
                </div>
              )}
            </div>
          ))}
        </div>
        <p className="visually-hidden" aria-live="polite">
          {label}. {scene.caption} {index === 2 ? resultText : ''}
        </p>
      </div>

      <PlaybackControls t={t} index={index} count={SCENES.length} onStep={setManualIndex} />
    </div>
  );
}
