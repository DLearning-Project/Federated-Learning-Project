import type { Concept } from '../engine/lessons';
import { DEVICES } from '../engine/devices';

/** Small static diagrams for the four ideas in Beginner. Plain SVG, same colours as the rest of the twin. */
const INK = 'var(--color-ink)';
const BG = 'var(--color-surface)';
const MUTED = 'var(--color-muted)';
const LINE = 'var(--color-border-strong)';

const Node = ({ x, y, cls, r = 10 }: { x: number; y: number; cls: 'rtx' | 'agx' | 'nano'; r?: number }) => (
  <g transform={`translate(${x} ${y})`}>
    <circle r={r} fill={DEVICES[cls].fill} stroke={INK} strokeWidth={1.5} />
    <text textAnchor="middle" y={4} fontSize={10} fontWeight={700} fill={cls === 'rtx' ? BG : INK}>
      {DEVICES[cls].letter}
    </text>
  </g>
);

const Box = ({ x, y, w = 56, label }: { x: number; y: number; w?: number; label: string }) => (
  <g>
    <rect x={x - w / 2} y={y - 12} width={w} height={24} rx={6} fill={BG} stroke={INK} strokeWidth={2} />
    <text x={x} y={y + 4} textAnchor="middle" fontSize={11} fontWeight={600} fill={INK}>
      {label}
    </text>
  </g>
);

const ring = (n: number, r: number, cx: number, cy: number) =>
  Array.from({ length: n }, (_, i) => ({ x: cx + r * Math.cos(-Math.PI / 2 + (2 * Math.PI * i) / n), y: cy + r * Math.sin(-Math.PI / 2 + (2 * Math.PI * i) / n) }));

function Star() {
  const cls = ['rtx', 'agx', 'nano', 'nano', 'agx', 'rtx'] as const;
  const pts = cls.map((_, i) => ({ x: 120 + 84 * Math.cos(-Math.PI / 2 + (2 * Math.PI * i) / 6), y: 54 + 36 * Math.sin(-Math.PI / 2 + (2 * Math.PI * i) / 6) }));
  return (
    <>
      {pts.map((p, i) => (
        <line key={i} x1={120} y1={54} x2={p.x} y2={p.y} stroke={LINE} strokeWidth={2} />
      ))}
      <rect x={90} y={42} width={60} height={24} rx={7} fill={BG} stroke="var(--color-orange)" strokeWidth={3} />
      <text x={120} y={58} textAnchor="middle" fontSize={11} fontWeight={600} fill={INK}>
        Server
      </text>
      {pts.map((p, i) => (
        <Node key={i} x={p.x} y={p.y} cls={cls[i]} />
      ))}
      <text x={120} y={112} textAnchor="middle" fontSize={10} fill={MUTED}>
        everything goes through one server
      </text>
    </>
  );
}

function Ring() {
  const pts = ring(6, 38, 120, 56);
  const cls = ['rtx', 'agx', 'nano', 'nano', 'agx', 'rtx'] as const;
  return (
    <>
      {pts.map((p, i) => {
        const q = pts[(i + 1) % pts.length];
        return <line key={i} x1={p.x} y1={p.y} x2={q.x} y2={q.y} stroke={INK} strokeWidth={2} />;
      })}
      <line x1={pts[0].x} y1={pts[0].y} x2={pts[3].x} y2={pts[3].y} stroke={LINE} strokeWidth={1.5} strokeDasharray="4 3" />
      <line x1={pts[1].x} y1={pts[1].y} x2={pts[4].x} y2={pts[4].y} stroke={LINE} strokeWidth={1.5} strokeDasharray="4 3" />
      {pts.map((p, i) => (
        <Node key={i} x={p.x} y={p.y} cls={cls[i]} />
      ))}
      <text x={120} y={112} textAnchor="middle" fontSize={10} fill={MUTED}>
        no centre · solid: ring · dashed: mesh
      </text>
    </>
  );
}

function Tree() {
  const edges = [60, 180];
  const leaves: [number, number, 'agx' | 'nano'][] = [
    [26, 100, 'nano'],
    [60, 100, 'agx'],
    [94, 100, 'nano'],
    [146, 100, 'nano'],
    [180, 100, 'agx'],
    [214, 100, 'nano'],
  ];
  return (
    <>
      {edges.map((x) => (
        <line key={x} x1={120} y1={22} x2={x} y2={60} stroke={INK} strokeWidth={2} />
      ))}
      {leaves.map(([x, y], i) => (
        <line key={i} x1={i < 3 ? 60 : 180} y1={60} x2={x} y2={y} stroke={LINE} strokeWidth={2} />
      ))}
      <Box x={120} y={18} label="Server" />
      {edges.map((x) => (
        <Node key={x} x={x} y={60} cls="rtx" r={12} />
      ))}
      {leaves.map(([x, y, c], i) => (
        <Node key={i} x={x} y={y} cls={c} />
      ))}
      <text x={4} y={64} fontSize={9} fill={MUTED}>
        edge
      </text>
    </>
  );
}

function Alpha() {
  const skew = [0.62, 0.2, 0.08, 0.04, 0.02, 0.01, 0.01, 0.01, 0.005, 0.005];
  const even = Array(10).fill(0.1);
  const panel = (x0: number, vals: number[], title: string, sub: string) => (
    <g>
      <line x1={x0} y1={92} x2={x0 + 104} y2={92} stroke={LINE} />
      {vals.map((v, k) => (
        <rect key={k} x={x0 + 2 + k * 10} y={92 - Math.max(1.5, 66 * v * 1.6)} width={7} height={Math.max(1.5, 66 * v * 1.6)} fill="var(--color-orange)" stroke={INK} strokeWidth={1} />
      ))}
      <text x={x0 + 52} y={106} textAnchor="middle" fontSize={11} fontWeight={600} fill={INK}>
        {title}
      </text>
      <text x={x0 + 52} y={14} textAnchor="middle" fontSize={10} fill={MUTED}>
        {sub}
      </text>
    </g>
  );
  return (
    <>
      {panel(6, skew, 'α = 0.1', 'few classes dominate')}
      {panel(130, even, 'α = 100', 'even mix')}
    </>
  );
}

const LABEL: Record<Concept['id'], string> = {
  centralized: 'Six devices each linked to one central server',
  decentralized: 'Six devices linked to their neighbours in a ring, with two dashed extra links for a mesh, and no central server',
  tree: 'A server above two RTX edge aggregators, each with three Jetson devices below it',
  alpha: 'Two small bar charts of class share: with α = 0.1 one class dominates, with α = 100 all ten classes are equal',
};

/** One diagram per idea. */
export function ConceptDiagram({ id }: { id: Concept['id'] }) {
  return (
    <svg viewBox="0 0 240 118" role="img" aria-label={LABEL[id]} className="dt-conceptsvg">
      {id === 'centralized' && <Star />}
      {id === 'decentralized' && <Ring />}
      {id === 'tree' && <Tree />}
      {id === 'alpha' && <Alpha />}
    </svg>
  );
}
