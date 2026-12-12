import { DEVICES, TOPOLOGIES } from '../engine/devices';
import { STATUS_TEXT, type SimResult, type TwinConfig } from '../engine/simulate';

const W = 560;
const H = 340;
const CX = W / 2;
const CY = H / 2 + 6;

interface P {
  x: number;
  y: number;
}

function circle(n: number, r: number, cx = CX, cy = CY, start = -Math.PI / 2): P[] {
  return Array.from({ length: n }, (_, i) => ({ x: cx + r * Math.cos(start + (2 * Math.PI * i) / Math.max(1, n)), y: cy + r * Math.sin(start + (2 * Math.PI * i) / Math.max(1, n)) }));
}

/** Where each client sits, plus the server and edges, for the chosen topology. */
export function layout(config: TwinConfig, result: SimResult) {
  const n = result.clients.length;
  const topo = config.topology;
  const rtxIdx = result.clients.filter((c) => c.cls === 'rtx').map((c) => c.index);
  const server: P | null = topo === 'star' || topo === 'hierarchical' ? { x: topo === 'star' ? CX : CX, y: topo === 'star' ? CY : 34 } : null;
  let pos: P[];
  const edges: [number | 'S', number | 'S'][] = [];

  if (topo === 'hierarchical' && rtxIdx.length > 0) {
    pos = Array(n).fill({ x: 0, y: 0 });
    const others = result.clients.filter((c) => c.cls !== 'rtx').map((c) => c.index);
    rtxIdx.forEach((ci, k) => {
      pos[ci] = { x: ((k + 1) * W) / (rtxIdx.length + 1), y: 130 };
      edges.push(['S', ci]);
    });
    others.forEach((ci, k) => {
      pos[ci] = { x: ((k + 1) * W) / (others.length + 1), y: 270 };
      edges.push([rtxIdx[k % rtxIdx.length], ci]);
    });
  } else if (topo === 'star' || topo === 'hierarchical') {
    pos = circle(n, 125);
    pos.forEach((_, i) => edges.push(['S', i]));
  } else {
    pos = circle(n, 125);
    if (topo === 'ring') pos.forEach((_, i) => n > 1 && edges.push([i, (i + 1) % n]));
    else for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) edges.push([i, j]);
  }
  return { pos, server, edges };
}

/** SVG view of the fleet and how updates flow. Node badges show each client's outcome in the chosen round. */
export function TopologyGraph({ config, result, round }: { config: TwinConfig; result: SimResult; round: number }) {
  const { pos, server, edges } = layout(config, result);
  const cells = result.rounds[Math.min(Math.max(round, 1), result.rounds.length) - 1]?.cells ?? [];
  const at = (e: number | 'S'): P => (e === 'S' ? (server as P) : pos[e]);
  const dense = edges.length > 40;
  const fellBack = config.topology === 'hierarchical' && !result.clients.some((c) => c.cls === 'rtx');
  const t = TOPOLOGIES[fellBack ? 'star' : config.topology];
  return (
    <figure className="dt-figure">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${t.label} with ${result.clients.length} devices. ${t.blurb}`} className="dt-svg">
        {edges.map(([a, b], i) => {
          const p = at(a);
          const q = at(b);
          return p && q ? <line key={i} x1={p.x} y1={p.y} x2={q.x} y2={q.y} stroke="var(--color-border-strong)" strokeWidth={dense ? 1 : 2} opacity={dense ? 0.55 : 1} /> : null;
        })}
        {server && (
          <g>
            <rect x={server.x - 34} y={server.y - 16} width={68} height={32} rx={8} fill="var(--color-surface)" stroke="var(--color-ink)" strokeWidth={2} />
            <text x={server.x} y={server.y + 5} textAnchor="middle" fontSize={14} fontWeight={600} fill="var(--color-ink)">
              Server
            </text>
          </g>
        )}
        {result.clients.map((c, i) => {
          const d = DEVICES[c.cls];
          const p = pos[i];
          const s = cells[i]?.status ?? 'ok';
          return (
            <g key={c.id} transform={`translate(${p.x} ${p.y})`}>
              <title>{`${c.id}: ${STATUS_TEXT[s].label}`}</title>
              <circle r={14} fill={d.fill} stroke="var(--color-ink)" strokeWidth={s === 'ok' ? 1.5 : 2.5} strokeDasharray={s === 'ok' ? undefined : '4 2'} />
              <text textAnchor="middle" y={5} fontSize={13} fontWeight={700} fill={c.cls === 'rtx' ? 'var(--color-surface)' : 'var(--color-ink)'}>
                {d.letter}
              </text>
              {s !== 'ok' && (
                <g transform="translate(12 -12)">
                  <circle r={9} fill="var(--color-surface)" stroke="var(--color-ink)" />
                  <text textAnchor="middle" y={4} fontSize={11} fontWeight={700} fill="var(--color-ink)">
                    {STATUS_TEXT[s].glyph}
                  </text>
                </g>
              )}
            </g>
          );
        })}
        {!server && (
          <text x={CX} y={CY + 4} textAnchor="middle" fontSize={14} fill="var(--color-muted)">
            {config.topology === 'ring' ? 'no central server' : 'peers only'}
          </text>
        )}
      </svg>
      <figcaption className="small muted">
        {fellBack ? 'No RTX Desktop to act as an edge aggregator, so this Tree is drawn and run as a Star. ' : ''}{t.blurb} Letters: R = RTX Desktop, A = Jetson AGX, N = Orin Nano. A badge means the client did not contribute in round {round} (L late, M memory, ✕ offline).
      </figcaption>
    </figure>
  );
}
