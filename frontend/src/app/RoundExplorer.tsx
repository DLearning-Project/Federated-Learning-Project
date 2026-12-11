import { useCallback, useEffect, useId, useRef, useState, type CSSProperties } from 'react';
import './RoundExplorer.css';

/**
 * "How one federated round works" (landing page): a server and three clients, one action per step.
 *
 * Playback modes
 * - static: the selected step's final state, no motion (initial state, and after choosing a step).
 * - playing: each step animates and holds for STEP_MS, then the next step starts; stops after step 4.
 * - paused: motion frozen in place; Play resumes from the same moment with the remaining time.
 * Reduced motion: no animations (every step shows its final state) with the same STEP_MS timing.
 */

const STEPS = [
  { label: 'Send the model', caption: 'The server sends the current shared model to each participating client.' },
  { label: 'Train locally', caption: 'Each client trains its copy of the model using its own local data.' },
  { label: 'Upload updates', caption: 'Clients send their model updates to the server. Raw data stays with each client.' },
  { label: 'Combine updates', caption: 'The server combines the updates into a shared model for the next round.' },
] as const;

const STEP_MS = 5000;

// Server status (inside the server box, always visible).
const SERVER_STATUS = ['Sending the shared model', 'Waiting for updates', 'Receiving updates', 'Combining updates'];
// Client status: under each client on wide screens, in one line below the diagram on phones.
const CLIENT_STATUS_WIDE = ['Model received', 'Training on local data', 'Stays local', ''];
const CLIENT_STATUS_NARROW = [
  'Clients: model received',
  'Clients: training on local data',
  'Local data: stays on each client',
  'Clients: waiting for the next round',
];

type Layout = ReturnType<typeof makeLayout>;
function makeLayout(narrow: boolean) {
  const W = narrow ? 360 : 640;
  const H = narrow ? 300 : 384;
  const clientW = narrow ? 104 : 160;
  const clientH = narrow ? 94 : 100;
  const clientY = narrow ? 196 : 244;
  const clientX = narrow ? [8, 128, 248] : [40, 240, 440];
  const server = narrow ? { x: 60, y: 8, w: 240, h: 100 } : { x: 170, y: 12, w: 300, h: 104 };
  const sc = server.x + server.w / 2;
  const spread = narrow ? 34 : 44;
  const top = server.y + server.h + 8; // where links meet the server
  const bottom = clientY - 8; // where links meet a client
  const iconY = server.y + (narrow ? 72 : 78); // icon row sits below the status line
  const clients = clientX.map((x, i) => {
    const cx = x + clientW / 2;
    const sx = sc + (i - 1) * spread;
    const slotY = clientY + (narrow ? 62 : 68);
    return {
      x,
      cx,
      dataX: x + clientW * 0.3,
      modelX: x + clientW * 0.7,
      slotY,
      down: [sx + 8, top, cx + 12, bottom] as const,
      up: [cx - 12, bottom, sx - 8, top] as const,
      inServer: [sc + (i - 1) * (narrow ? 30 : 36), iconY] as const,
    };
  });
  return {
    narrow,
    W,
    H,
    clientW,
    clientH,
    clientY,
    server,
    sc,
    iconY,
    clients,
    icon: narrow ? 24 : 28,
    font: narrow ? { title: 20, status: 16, client: 17 } : { title: 24, status: 18, client: 22, under: 16 },
  };
}
const at = (l: readonly number[], t: number) => [l[0] + (l[2] - l[0]) * t, l[1] + (l[3] - l[1]) * t] as const;
/** Fraction along a link where an icon of `size` stops clear of the arrowhead. */
const clearT = (l: readonly number[], size: number) => 1 - (7 * 2.5 + size / 2 + 4) / Math.hypot(l[2] - l[0], l[3] - l[1]);

/** CSS custom properties for a 4-point path; the element rests at point 3. */
function path4(p: (readonly number[])[], delay: number): CSSProperties {
  const v: Record<string, string> = { '--d': `${delay}ms` };
  p.forEach(([x, y], i) => {
    v[`--x${i}`] = `${x}px`;
    v[`--y${i}`] = `${y}px`;
  });
  return v as CSSProperties;
}

function ModelGlyph({ size }: { size: number }) {
  const h = size / 2;
  const s = size / 28;
  return (
    <>
      <rect x={-h} y={-h} width={size} height={size} rx={6 * s} fill="var(--color-ink)" />
      <path d={`M${-7 * s} ${-5 * s}h${14 * s}M${-7 * s} 0h${14 * s}M${-7 * s} ${5 * s}h${14 * s}`} stroke="var(--color-surface)" strokeWidth={2} strokeLinecap="round" />
    </>
  );
}
function UpdateGlyph({ size }: { size: number }) {
  const r = size / 2;
  const s = size / 28;
  return (
    <>
      <circle r={r} fill="var(--color-orange)" />
      <path d={`M${-6 * s} 0h${12 * s}M0 ${-6 * s}v${12 * s}`} stroke="var(--color-surface)" strokeWidth={2.5} strokeLinecap="round" />
    </>
  );
}
function DataGlyph({ x, y, narrow, strong }: { x: number; y: number; narrow: boolean; strong: boolean }) {
  const rx = narrow ? 11 : 13;
  const h = narrow ? 20 : 24;
  const top = y - h / 2;
  return (
    <g>
      {strong && <rect x={x - rx - 6} y={top - 9} width={2 * rx + 12} height={h + 20} rx={8} fill="var(--color-yellow)" opacity={0.55} />}
      <ellipse cx={x} cy={top} rx={rx} ry={4.5} fill="var(--color-surface)" stroke="var(--color-ink)" strokeWidth={strong ? 2.2 : 1.5} />
      <path d={`M${x - rx} ${top}v${h}a${rx} 4.5 0 0 0 ${2 * rx} 0v${-h}`} fill="var(--color-surface)" stroke="var(--color-ink)" strokeWidth={strong ? 2.2 : 1.5} />
      <ellipse cx={x} cy={top} rx={rx} ry={4.5} fill="none" stroke="var(--color-ink)" strokeWidth={strong ? 2.2 : 1.5} />
    </g>
  );
}

function useNarrow() {
  const query = '(max-width: 600px)';
  const [narrow, setNarrow] = useState(() => typeof window !== 'undefined' && window.matchMedia(query).matches);
  useEffect(() => {
    const mq = window.matchMedia(query);
    const on = () => setNarrow(mq.matches);
    on();
    mq.addEventListener('change', on);
    return () => mq.removeEventListener('change', on);
  }, []);
  return narrow;
}

type Mode = 'static' | 'playing' | 'paused';

export function RoundExplorer() {
  const id = useId().replace(/:/g, '');
  const narrow = useNarrow();
  const L: Layout = makeLayout(narrow);
  const [step, setStep] = useState(0);
  const [mode, setMode] = useState<Mode>('static');
  const [run, setRun] = useState(0); // remounts the step's animated layer to restart it
  const remaining = useRef(STEP_MS);
  const startedAt = useRef(0);

  // Advance after the remaining time of the current step; stop (static final state) after step 4.
  useEffect(() => {
    if (mode !== 'playing') return;
    startedAt.current = performance.now();
    const timer = window.setTimeout(() => {
      remaining.current = STEP_MS;
      if (step < STEPS.length - 1) {
        setStep(step + 1);
        setRun((r) => r + 1);
      } else {
        setMode('static');
      }
    }, remaining.current);
    return () => window.clearTimeout(timer);
  }, [mode, step, run]);

  const choose = (i: number) => {
    setMode('static');
    setStep(i);
    remaining.current = STEP_MS;
  };
  const start = useCallback((from: number) => {
    setStep(from);
    setRun((r) => r + 1);
    remaining.current = STEP_MS;
    setMode('playing');
  }, []);
  const togglePlay = () => {
    if (mode === 'playing') {
      remaining.current = Math.max(0, remaining.current - (performance.now() - startedAt.current));
      setMode('paused');
    } else if (mode === 'paused') {
      setMode('playing'); // resume: same animation layer, remaining time
    } else {
      start(step === STEPS.length - 1 ? 0 : step);
    }
  };

  const current = STEPS[step];
  const accent = 'var(--color-orange)';
  const ink = 'var(--color-ink)';
  const faded = 'var(--color-chart-light)';
  const animClass = mode === 'static' ? '' : mode === 'paused' ? 'rx-anim rx-paused' : 'rx-anim';
  const { server: S, font: F } = L;
  const titleY = S.y + (narrow ? 24 : 30);
  const statusY = S.y + (narrow ? 46 : 56);

  const clientStatus = narrow ? CLIENT_STATUS_NARROW : CLIENT_STATUS_WIDE;

  return (
    <section className="card rx" aria-labelledby={`${id}-h`}>
      <h2 id={`${id}-h`} className="rx-title">
        How one federated round works
      </h2>

      <ol className="rx-steps" aria-label="Steps in one round">
        {STEPS.map((s, i) => (
          <li key={s.label}>
            <button type="button" className="rx-step" aria-current={i === step ? 'step' : undefined} onClick={() => choose(i)}>
              <span className="rx-step-num" aria-hidden>
                {i + 1}
              </span>
              <span className="rx-step-label">{s.label}</span>
            </button>
          </li>
        ))}
      </ol>

      <div className="rx-bar">
        <div className="rx-controls">
          <button type="button" className="btn btn-primary" onClick={togglePlay}>
            {mode === 'playing' ? 'Pause' : 'Play round'}
          </button>
          <button type="button" className="btn btn-secondary" onClick={() => start(0)}>
            Replay
          </button>
        </div>
        <ul className="legend rx-legend" aria-label="Diagram key">
          <li>
            <svg viewBox="-16 -16 32 32" width="18" height="18" aria-hidden>
              <ModelGlyph size={28} />
            </svg>
            Shared model
          </li>
          <li>
            <svg viewBox="-16 -16 32 32" width="18" height="18" aria-hidden>
              <UpdateGlyph size={28} />
            </svg>
            Model update
          </li>
          <li>
            <svg viewBox="-16 -18 32 36" width="16" height="18" aria-hidden>
              <DataGlyph x={0} y={0} narrow={false} strong={false} />
            </svg>
            Local data
          </li>
        </ul>
      </div>

      <figure className="rx-figure">
        <svg
          className={`chart rx-svg ${animClass}`}
          viewBox={`0 0 ${L.W} ${L.H}`}
          style={{ aspectRatio: `${L.W} / ${L.H}` }}
          role="img"
          aria-labelledby={`${id}-t`}
        >
          <title id={`${id}-t`}>A server connected to three clients. The caption below describes the current step.</title>
          <defs>
            {[
              ['up', accent],
              ['down', ink],
            ].map(([k, c]) => (
              <marker key={k} id={`${id}-a-${k}`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
                <path d="M0 0 10 5 0 10z" fill={c} />
              </marker>
            ))}
          </defs>

          {/* Links: only the active direction is solid with an arrowhead. */}
          {L.clients.map((c) => (
            <g key={c.x}>
              <line x1={c.up[0]} y1={c.up[1]} x2={c.up[2]} y2={c.up[3]} stroke={step === 2 ? accent : faded} strokeWidth={step === 2 ? 2.5 : 1.25} strokeDasharray={step === 2 ? undefined : '4 5'} markerEnd={step === 2 ? `url(#${id}-a-up)` : undefined} />
              <line x1={c.down[0]} y1={c.down[1]} x2={c.down[2]} y2={c.down[3]} stroke={step === 0 ? ink : faded} strokeWidth={step === 0 ? 2.5 : 1.25} strokeDasharray={step === 0 ? undefined : '4 5'} markerEnd={step === 0 ? `url(#${id}-a-down)` : undefined} />
            </g>
          ))}

          {/* Server with a status line that is always visible. */}
          <rect x={S.x} y={S.y} width={S.w} height={S.h} rx={14} fill="var(--color-surface)" stroke={step === 3 ? accent : ink} strokeWidth={step === 3 ? 3 : 1.5} />
          <text x={L.sc} y={titleY} textAnchor="middle" fontSize={F.title} fontWeight={600}>
            Server
          </text>

          {/* Clients: label, local data and (from step 1) the client's copy of the model. */}
          {L.clients.map((c, i) => (
            <g key={c.x}>
              <rect
                x={c.x}
                y={L.clientY}
                width={L.clientW}
                height={L.clientH}
                rx={12}
                fill={step === 1 ? 'var(--color-subtle)' : 'var(--color-surface)'}
                stroke={step === 1 ? ink : faded}
                strokeWidth={step === 1 ? 2.5 : 1.5}
              />
              <text x={c.cx} y={L.clientY + (narrow ? 24 : 30)} textAnchor="middle" fontSize={F.client} fontWeight={600}>
                Client {i + 1}
              </text>
              <DataGlyph x={c.dataX} y={c.slotY} narrow={narrow} strong={step === 1 || step === 2} />
              {(step === 1 || step === 2) && (
                <g transform={`translate(${c.modelX} ${c.slotY})`} opacity={step === 2 ? 0.35 : 1}>
                  <g className={step === 1 ? 'rx-a rx-train' : undefined}>
                    <ModelGlyph size={L.icon} />
                  </g>
                </g>
              )}
            </g>
          ))}

          {/* The step's moving layer; remounted (key) to restart, frozen in place on Pause. */}
          <g key={`${step}-${run}-${narrow}`}>
            {step === 0 && (
              <>
                <g transform={`translate(${L.sc} ${L.iconY})`}>
                  <ModelGlyph size={L.icon} />
                </g>
                {L.clients.map((c, i) => (
                  <g key={i} className="rx-a rx-tok rx-path" style={path4([[c.down[0], c.down[1]], at(c.down, 0.3), at(c.down, clearT(c.down, L.icon)), [c.modelX, c.slotY]], i * 250)}>
                    <ModelGlyph size={L.icon} />
                  </g>
                ))}
              </>
            )}
            {step === 2 &&
              L.clients.map((c, i) => (
                <g key={i} className="rx-a rx-tok rx-path" style={path4([[c.modelX, c.slotY], [c.up[0], c.up[1]], at(c.up, 0.45), at(c.up, clearT(c.up, L.icon))], i * 250)}>
                  <UpdateGlyph size={L.icon} />
                </g>
              ))}
            {step === 3 && (
              <>
                {L.clients.map((c, i) => (
                  <g key={i} className="rx-a rx-tok rx-merge" style={path4([at(c.up, clearT(c.up, L.icon)), [c.up[2], c.up[3]], c.inServer, [L.sc, L.iconY]], i * 150)}>
                    <UpdateGlyph size={L.icon} />
                  </g>
                ))}
                <g transform={`translate(${L.sc} ${L.iconY})`}>
                  <g className="rx-a rx-appear">
                    <ModelGlyph size={L.icon} />
                  </g>
                </g>
              </>
            )}

            {/* Server status: a crossfade on step 4 ("Combining updates" then "Shared model ready"). */}
            {step === 3 ? (
              <>
                <text className="rx-a rx-status-out" x={L.sc} y={statusY} textAnchor="middle" fontSize={F.status} fontWeight={600} fill={accent}>
                  Combining updates
                </text>
                <g className="rx-a rx-status-in">
                  <rect x={L.sc - (narrow ? 92 : 104)} y={statusY - F.status - 1} width={narrow ? 184 : 208} height={F.status + 9} rx={(F.status + 9) / 2} fill="var(--color-yellow)" />
                  <text x={L.sc} y={statusY} textAnchor="middle" fontSize={F.status} fontWeight={600}>
                    Shared model ready
                  </text>
                </g>
              </>
            ) : (
              <text x={L.sc} y={statusY} textAnchor="middle" fontSize={F.status} className="label-muted">
                {SERVER_STATUS[step]}
              </text>
            )}

            {/* Wide screens: client status under each client. */}
            {!narrow &&
              CLIENT_STATUS_WIDE[step] &&
              L.clients.map((c, i) => (
                <text
                  key={i}
                  className={`rx-a rx-under ${step === 0 ? 'rx-under-late' : ''}`}
                  x={step === 2 ? c.dataX : c.cx}
                  y={L.clientY + L.clientH + 26}
                  textAnchor="middle"
                  fontSize={F.under}
                  fontWeight={600}
                >
                  {CLIENT_STATUS_WIDE[step]}
                </text>
              ))}
          </g>
        </svg>

        {narrow && (
          <p className="rx-client-status" aria-hidden>
            {clientStatus.map((t, i) => (
              <span key={t} className={i === step ? 'rx-on' : 'rx-off'}>
                {t}
              </span>
            ))}
          </p>
        )}

        <figcaption className="rx-caption">
          {/* Spacers reserve the tallest caption; one persistent live region holds the current text. */}
          {STEPS.map((s, i) => (
            <p key={s.label} className="rx-caption-spacer" aria-hidden>
              <strong>
                Step {i + 1}. {s.label}:
              </strong>{' '}
              {s.caption}
            </p>
          ))}
          <p className="rx-caption-current" aria-live="polite" aria-atomic="true">
            <strong>
              Step {step + 1}. {current.label}:
            </strong>{' '}
            {current.caption}
          </p>
        </figcaption>
      </figure>
    </section>
  );
}
