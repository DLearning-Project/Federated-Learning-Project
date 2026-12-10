import { useLayoutEffect, useRef, type ReactNode } from 'react';
import { M } from './Math';

export type HowMethod = 'FedIT' | 'FLoRA' | 'FFA-LoRA' | 'FLoRIST';

// The definition says what the method does; the diagram shows what moves or changes.
const DEFINITIONS: Record<HowMethod, ReactNode> = {
  FedIT: <>The server averages <M tex="A" /> and <M tex="B" /> separately, then multiplies the averages.</>,
  FLoRA: <>The server stacks the client factors to preserve the exact weighted update.</>,
  'FFA-LoRA': <>Both clients share a frozen <M tex="A" />. The server averages only <M tex="B" />.</>,
  FLoRIST: <>The server combines the updates, then keeps enough components to meet the energy target.</>,
};

/** Cell fills. c1 = client 1 (solid yellow), c2 = client 2 (hatched orange), mix = averaged (split diagonally),
 * server = new factors from the SVD (grey), shared = frozen shared A (light, dashed outline). */
type Fill = 'c1' | 'c2' | 'mix' | 'server' | 'shared';
const U = 18; // one matrix entry
const LABEL_GAP = 14; // block bottom to label baseline
const fmt = (value: number) => Number(value.toFixed(3));

function Cell({ x, y, fill }: { x: number; y: number; fill: Fill }) {
  if (fill === 'mix') {
    return <g>
      <path d={`M${x} ${y}h${U}L${x} ${y + U}z`} className="f-c1" />
      <path d={`M${x + U} ${y}v${U}h${-U}z`} className="f-c2" />
      <rect x={x} y={y} width={U} height={U} className="f-grid f-none" />
    </g>;
  }
  return <rect x={x} y={y} width={U} height={U} className={`f-${fill} f-grid`} />;
}

/** A matrix drawn as rows × cols cells, so B (d × r) is tall and A (r × d) is wide. */
function Mat({ x, y, rows, cols, fill, label, dashed, labelY }: {
  x: number; y: number; rows: number; cols: number;
  fill: Fill | ((i: number, j: number) => Fill);
  label?: ReactNode; dashed?: boolean;
  /** Shared label baseline for a group of blocks of different heights. */
  labelY?: number;
}) {
  const cells = [];
  for (let i = 0; i < rows; i += 1) for (let j = 0; j < cols; j += 1) {
    cells.push(<Cell key={`${i}-${j}`} x={x + j * U} y={y + i * U} fill={typeof fill === 'function' ? fill(i, j) : fill} />);
  }
  return <g>
    {cells}
    <rect x={x} y={y} width={cols * U} height={rows * U} className={dashed ? 'f-outline f-dashed' : 'f-outline'} />
    {label && <text x={x + (cols * U) / 2} y={labelY ?? y + rows * U + LABEL_GAP} textAnchor="middle" fontSize="12">{label}</text>}
  </g>;
}

const Sub = ({ children }: { children: ReactNode }) => <tspan baselineShift="sub" fontSize="8.5">{children}</tspan>;
const T = ({ x, y, children, size = 12, anchor = 'start', bold }: { x: number; y: number; children: ReactNode; size?: number; anchor?: 'start' | 'middle' | 'end'; bold?: boolean }) =>
  <text x={x} y={y} fontSize={size} textAnchor={anchor} fontWeight={bold ? 700 : 400}>{children}</text>;

function Path({ label, children }: { label: string; children?: ReactNode }) {
  return (
    <li className="lm-how-path" aria-label={label} data-path={label}>
      <span className="lm-how-arrow" aria-hidden />
      <span className="lm-how-path-label">{label}</span>
      {children && <span className="lm-how-path-items">{children}</span>}
    </li>
  );
}

export function HowItWorks({ method, weight, p, target, retained, singular, d = 2, r = 1 }: {
  method: HowMethod;
  weight: number;
  p: number;
  target: number;
  retained: number;
  singular: number[];
  /** Layer size (d × d) and local adapter rank r from the live example. */
  d?: number;
  r?: number;
}) {
  const shared = method === 'FFA-LoRA';
  const w = weight / 100;
  const w1 = fmt(w);
  const w2 = fmt(1 - w);
  const BH = d * U; // height of a B block
  const AW = d * U; // width of an A block
  const rr = r * U;
  const top = Math.max(...singular);
  const byCol = (j: number): Fill => (j < r ? 'c1' : 'c2');
  const byRow = (i: number): Fill => (i < r ? 'c1' : 'c2');

  // ---------- Clients ----------
  const clientH = 200; // trimmed to content after render
  const clients = (
    <svg viewBox={`0 0 240 ${clientH}`} className="lm-how-svg" role="img"
      aria-label={`Client 1 (weight ${weight}%) holds B1 (${d} × ${r})${shared ? '' : ` and A1 (${r} × ${d})`}. Client 2 (weight ${100 - weight}%) holds B2${shared ? '' : ' and A2'}.${shared ? ' Both clients hold the same shared, frozen A.' : ''}`}>
      {([1, 2] as const).map((c) => {
        const x0 = 4 + (c - 1) * 118;
        const fill: Fill = c === 1 ? 'c1' : 'c2';
        return <g key={c}>
          <rect x={x0} y={2} width={114} height={28 + BH + LABEL_GAP + 8} rx={6} className="f-box" />
          <T x={x0 + 57} y={18} anchor="middle" bold>Client {c} · {c === 1 ? weight : 100 - weight}%</T>
          <g data-anchor="">
            <Mat x={shared ? x0 + 48 : x0 + 20} y={28} rows={d} cols={r} fill={fill} labelY={28 + BH + LABEL_GAP} label={<>B<Sub>{c}</Sub> {d}×{r}</>} />
            {!shared && <Mat x={x0 + 52} y={28 + BH - rr} rows={r} cols={d} fill={fill} labelY={28 + BH + LABEL_GAP} label={<>A<Sub>{c}</Sub> {r}×{d}</>} />}
          </g>
        </g>;
      })}
      {shared && <g>
        <rect x={4} y={28 + BH + LABEL_GAP + 16} width={232} height={rr + 36} rx={6} className="f-box f-dashed" />
        <Mat x={120 - AW / 2} y={28 + BH + LABEL_GAP + 24} rows={r} cols={d} fill="shared" dashed />
        <T x={120} y={28 + BH + LABEL_GAP + rr + 42} anchor="middle">Shared, frozen A (both clients)</T>
      </g>}
    </svg>
  );

  // ---------- Server ----------
  // Vertical rhythm shared by every method: section title baseline, blocks below it,
  // labels LABEL_GAP under the blocks, and STEP from one label baseline to the next title baseline.
  const TITLE = 12;
  const BLOCK = TITLE + 8;
  const STEP = 26;
  const averageRow = (y: number, name: 'B' | 'A', title: string) => {
    const tall = name === 'B';
    const h = tall ? BH : rr;
    const wid = tall ? rr : AW;
    const rows = tall ? d : r;
    const cols = tall ? r : d;
    const x2 = 10 + wid + 22;
    const x3 = x2 + wid + 24;
    return <g>
      <T x={10} y={y - 8} bold>{title}</T>
      <Mat x={10} y={y} rows={rows} cols={cols} fill="c1" label={<>{w1}·{name}<Sub>1</Sub></>} />
      <T x={10 + wid + 11} y={y + h / 2 + 4} anchor="middle" size={13}>+</T>
      <Mat x={x2} y={y} rows={rows} cols={cols} fill="c2" label={<>{w2}·{name}<Sub>2</Sub></>} />
      <T x={x2 + wid + 12} y={y + h / 2 + 4} anchor="middle" size={13}>→</T>
      <Mat x={x3} y={y} rows={rows} cols={cols} fill="mix" label={<>{name}<Sub>avg</Sub></>} />
    </g>;
  };

  const SW = 270;
  const serverH = 400; // trimmed to content after render
  let server: ReactNode = null;
  let serverLabel = '';
  const labelBase = BLOCK + BH + LABEL_GAP; // label baseline under the first row of blocks
  if (method === 'FedIT') {
    const yA = labelBase + STEP + 8; // second row's blocks
    const aLabel = yA + rr + LABEL_GAP;
    server = <>
      <g data-anchor="">{averageRow(BLOCK, 'B', 'Weighted average of B')}</g>
      {averageRow(yA, 'A', 'Weighted average of A')}
      <T x={186} y={TITLE} bold>Multiply</T>
      <Mat x={186} y={BLOCK} rows={d} cols={r} fill="mix" />
      <T x={186 + rr + 10} y={BLOCK + BH / 2 + 4} anchor="middle" size={13}>×</T>
      <Mat x={186 + rr + 20} y={BLOCK + (BH - rr) / 2} rows={r} cols={d} fill="mix" />
      <T x={10} y={aLabel + 22}>This can pair B from one client</T>
      <T x={10} y={aLabel + 37}>with A from another.</T>
    </>;
    serverLabel = `The server forms B_avg = ${w1}·B1 + ${w2}·B2 and A_avg = ${w1}·A1 + ${w2}·A2, then multiplies B_avg × A_avg. This can pair B from one client with A from another.`;
  } else if (method === 'FLoRA') {
    const xA = 20 + 2 * rr + 32;
    server = <>
      <T x={10} y={TITLE} bold>Stack the client factors</T>
      <g data-anchor=""><Mat x={20} y={BLOCK} rows={d} cols={2 * r} fill={(_, j) => byCol(j)} label={<>[B<Sub>1</Sub> | B<Sub>2</Sub>]</>} /></g>
      <T x={20 + 2 * rr + 16} y={BLOCK + BH / 2 + 4} anchor="middle" size={13}>×</T>
      <Mat x={xA} y={BLOCK + BH - 2 * rr} rows={2 * r} cols={d} fill={(i) => byRow(i)} label={<>[{w1}A<Sub>1</Sub> ; {w2}A<Sub>2</Sub>]</>} />
      <T x={xA - 6} y={labelBase + 21}>This example applies the</T>
      <T x={xA - 6} y={labelBase + 35}>client weights to A.</T>
      <T x={170} y={BLOCK + BH / 2 - 8}>Products add up:</T>
      <T x={170} y={BLOCK + BH / 2 + 11}>B<Sub>1</Sub>·{w1}A<Sub>1</Sub> +</T>
      <T x={170} y={BLOCK + BH / 2 + 31}>B<Sub>2</Sub>·{w2}A<Sub>2</Sub></T>
      <T x={10} y={labelBase + 35 + 22}>Each B column meets only its own A row.</T>
    </>;
    serverLabel = `The server places B1 and B2 side by side and stacks ${w1}·A1 above ${w2}·A2. Their product is B1·${w1}·A1 + B2·${w2}·A2, the exact weighted sum. This example applies the client weights to A.`;
  } else if (shared) {
    // Averaged B and the frozen A form the adapter each client uses: draw them as one framed pair.
    const xB = 10 + rr + 22 + rr + 24;
    const xS = xB + rr + 18;
    server = <>
      <g data-anchor="">{averageRow(BLOCK, 'B', 'Weighted average of B')}</g>
      <rect x={xB - 8} y={BLOCK - 6} width={xS + AW + 16 - xB} height={BH + LABEL_GAP + 12} rx={6} className="f-pair" />
      <Mat x={xS} y={BLOCK + BH - rr} rows={r} cols={d} fill="shared" dashed label="frozen A" />
      <T x={xB - 8} y={labelBase + 26}>A is not sent after setup.</T>
    </>;
    serverLabel = `Only B travels: the server forms B_avg = ${w1}·B1 + ${w2}·B2, which pairs with the shared, frozen A. A is not sent after setup.`;
  } else {
    const barX = 92;
    const barW = 108;
    const xA = 20 + 2 * rr + 26;
    const xU = xA + AW + 26;
    const gap = 16; // one gap between consecutive numbered steps
    const boxTop = labelBase + 5 + gap;
    const boxH = 48;
    const t3 = boxTop + boxH + gap + 10; // step 3 title baseline
    const bars = t3 + 24;
    const barsEnd = bars + singular.length * 22 - 8;
    server = <>
      <T x={10} y={TITLE} bold>1. Weighted stacking</T>
      <g data-anchor=""><Mat x={20} y={BLOCK} rows={d} cols={2 * r} fill={(_, j) => byCol(j)} label={<>[B<Sub>1</Sub> | B<Sub>2</Sub>]</>} /></g>
      <T x={20 + 2 * rr + 13} y={BLOCK + BH / 2 + 4} anchor="middle" size={13}>×</T>
      <Mat x={xA} y={BLOCK + BH - 2 * rr} rows={2 * r} cols={d} fill={(i) => byRow(i)} label={<>[{w1}A<Sub>1</Sub> ; {w2}A<Sub>2</Sub>]</>} />
      <T x={xA + AW + 13} y={BLOCK + BH / 2 + 4} anchor="middle" size={13}>=</T>
      <Mat x={xU} y={BLOCK} rows={d} cols={d} fill="mix" label="update" />
      <rect x={6} y={boxTop} width={SW - 12} height={boxH} rx={5} className="f-step" />
      <T x={14} y={boxTop + 15} bold>2. SVD (simplified)</T>
      <T x={14} y={boxTop + 29}>The toy update is diagonal, so its</T>
      <T x={14} y={boxTop + 42}>singular values are {singular.map(fmt).join(' and ')}.</T>
      <T x={10} y={t3} bold>3. Keep components to meet</T>
      <T x={10} y={t3 + 14} bold>the energy target</T>
      {singular.map((value, i) => {
        const kept = i < p;
        const y = bars + i * 22;
        return <g key={i}>
          <T x={10} y={y + 11}>Component {i + 1}</T>
          <rect x={barX} y={y} width={barW} height={14} className="f-track" />
          <rect x={barX} y={y} width={(value / top) * barW} height={14} className={kept ? 'f-kept' : 'f-drop'} />
          <T x={barX + barW + 6} y={y + 11} bold={kept}>{kept ? 'Kept' : 'Discarded'}</T>
        </g>;
      })}
      <T x={10} y={barsEnd + 16}>Energy target <tspan fontWeight={700}>{target}%</tspan> · Energy retained <tspan fontWeight={700}>{fmt(retained)}%</tspan></T>
      <T x={10} y={barsEnd + 16 + gap + 13} bold>4. Return the rank-{p} adapter</T>
    </>;
    serverLabel = `1. Weighted stacking of B1, B2 and ${w1}·A1, ${w2}·A2 gives the ${d} × ${d} update. 2. SVD, simplified: the toy update is diagonal, so its singular values are ${singular.map(fmt).join(' and ')}. 3. ${singular.map((_, i) => `Component ${i + 1} ${i < p ? 'kept' : 'discarded'}`).join(', ')}; energy target ${target}%, energy retained ${fmt(retained)}%. 4. Return the rank-${p} adapter.`;
  }

  // ---------- Back to each client ----------
  // Blocks start at the top; labels share one baseline; the caption sits right below.
  const BY = 4;
  const backLabelY = BY + BH + LABEL_GAP;
  const capY = backLabelY + 24;
  const backH = 200; // trimmed to content after render
  let back: ReactNode;
  let backLabel = '';
  const pair = (b: ReactNode, a2: ReactNode) => <g data-anchor="">{b}{a2}</g>;
  if (method === 'FLoRIST') {
    back = <>
      {pair(
        <Mat x={20} y={BY} rows={d} cols={p} fill="server" labelY={backLabelY} label={<>B<Sub>p</Sub> {d}×{p}</>} />,
        <Mat x={20 + p * U + 24} y={BY + BH - p * U} rows={p} cols={d} fill="server" labelY={backLabelY} label={<>A<Sub>p</Sub> {p}×{d}</>} />,
      )}
      <T x={10} y={capY} bold>rank {p}</T>
    </>;
    backLabel = `Each client receives B_p (${d} × ${p}) and A_p (${p} × ${d}), rank ${p}.`;
  } else if (method === 'FLoRA') {
    back = <>
      {pair(
        <Mat x={20} y={BY} rows={d} cols={2 * r} fill={(_, j) => byCol(j)} labelY={backLabelY} label="stacked B" />,
        <Mat x={20 + 2 * rr + 24} y={BY + BH - 2 * rr} rows={2 * r} cols={d} fill={(i) => byRow(i)} labelY={backLabelY} label="stacked A" />,
      )}
      <T x={10} y={capY} bold>Stacked width: {2 * r}</T>
    </>;
    backLabel = `Each client receives the stacked B (${d} × ${2 * r}) and stacked A (${2 * r} × ${d}). Stacked width: ${2 * r}.`;
  } else if (shared) {
    back = <>
      {pair(
        <Mat x={20} y={BY} rows={d} cols={r} fill="mix" labelY={backLabelY} label={<>B<Sub>avg</Sub></>} />,
        <Mat x={20 + rr + 26} y={BY + BH - rr} rows={r} cols={d} fill="shared" dashed labelY={backLabelY} label="shared A" />,
      )}
      <T x={10} y={capY} bold>Averaged B</T>
      <T x={10} y={capY + 15}>A is already at the client</T>
    </>;
    backLabel = 'Each client receives only the averaged B and reuses its shared, frozen A.';
  } else {
    back = <>
      {pair(
        <Mat x={20} y={BY} rows={d} cols={r} fill="mix" labelY={backLabelY} label={<>B<Sub>avg</Sub></>} />,
        <Mat x={20 + rr + 26} y={BY + BH - rr} rows={r} cols={d} fill="mix" labelY={backLabelY} label={<>A<Sub>avg</Sub></>} />,
      )}
      <T x={10} y={capY} bold>rank {r}</T>
    </>;
    backLabel = `Each client receives B_avg (${d} × ${r}) and A_avg (${r} × ${d}), rank ${r}.`;
  }

  // After each render: trim every SVG's viewBox height to its drawing, then (side-by-side layout only)
  // move the Upload and Return arrows to the vertical centre of the matrix groups they connect.
  const flowRef = useRef<HTMLOListElement>(null);
  useLayoutEffect(() => {
    const flow = flowRef.current;
    if (!flow) return undefined;
    const layout = () => {
      flow.querySelectorAll<SVGSVGElement>('svg.lm-how-svg').forEach((svg) => {
        const vb = svg.viewBox.baseVal;
        const box = svg.getBBox();
        // Text boxes include descenders and subscripts; keep a small margin so nothing touches the edge.
        const y = Math.floor(box.y - 2);
        const h = Math.ceil(box.y + box.height + 4) - y;
        // Shift the left edge to the drawing too (width unchanged, so the scale and text size stay the same).
        const x = Math.floor(box.x - 2);
        if (h > 0 && (Math.abs(vb.x - x) > 0.5 || Math.abs(vb.y - y) > 0.5 || Math.abs(vb.height - h) > 0.5)) svg.setAttribute('viewBox', `${x} ${y} ${vb.width} ${h}`);
      });
      const stacked = getComputedStyle(flow).gridTemplateColumns.split(' ').length < 3;
      const stages = [...flow.querySelectorAll<HTMLElement>(':scope > .lm-how-stage')];
      const centre = (stage: HTMLElement) => {
        const blocks = [...stage.querySelectorAll('[data-anchor] rect.f-outline')].map((el) => el.getBoundingClientRect());
        if (!blocks.length) return null;
        return (Math.min(...blocks.map((b) => b.top)) + Math.max(...blocks.map((b) => b.bottom))) / 2;
      };
      const top = flow.getBoundingClientRect().top;
      flow.querySelectorAll<HTMLElement>(':scope > .lm-how-path').forEach((path, i) => {
        if (stacked) { path.style.paddingTop = ''; return; }
        const a = centre(stages[i]);
        const b = centre(stages[i + 1]);
        const arrow = path.querySelector<HTMLElement>('.lm-how-arrow');
        if (a === null || b === null || !arrow) return;
        path.style.paddingTop = `${Math.max(0, (a + b) / 2 - top - arrow.offsetHeight / 2)}px`;
      });
    };
    layout();
    const observer = new ResizeObserver(layout);
    observer.observe(flow);
    return () => observer.disconnect();
  });

  return (
    <section className="card lm-how" aria-labelledby="lm-how-title">
      <svg width="0" height="0" className="lm-how-defs" aria-hidden focusable="false">
        <defs>
          <pattern id="lm-how-c2" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <rect width="6" height="6" fill="#f58a00" /><rect width="2" height="6" fill="#fff" fillOpacity="0.6" />
          </pattern>
          <pattern id="lm-how-drop" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <rect width="6" height="6" fill="#fff" /><rect width="2.5" height="6" fill="#9a9a96" />
          </pattern>
        </defs>
      </svg>
      <h2 id="lm-how-title" className="lm-dev-label">How it works · <span className="lm-how-method">{method}</span></h2>
      <p className="lm-how-def">{DEFINITIONS[method]}</p>
      <p className="lm-how-key small" aria-hidden>
        <span><span className="lm-how-swatch" data-fill="c1" /> Client 1</span>
        <span><span className="lm-how-swatch" data-fill="c2" /> Client 2 (hatched)</span>
        {method !== 'FLoRA' && <span><span className="lm-how-swatch" data-fill="mix" /> Mixed (both clients)</span>}
        {method === 'FLoRIST' && <span><span className="lm-how-swatch" data-fill="server" /> From the SVD</span>}
        {shared && <span><span className="lm-how-swatch" data-fill="shared" /> Shared, frozen</span>}
        <span className="lm-how-key-dims">B is tall ({d} × {r}), A is wide ({r} × {d})</span>
      </p>
      <ol className="lm-how-flow" ref={flowRef}>
        <li className="lm-how-stage"><h3>Clients</h3>{clients}</li>
        <Path label="Upload">{shared ? <>B<sub>1</sub>, B<sub>2</sub></> : <>B<sub>1</sub>, A<sub>1</sub>, B<sub>2</sub>, A<sub>2</sub></>}</Path>
        <li className="lm-how-stage lm-how-server">
          <h3>Server</h3>
          <svg viewBox={`0 0 ${SW} ${serverH}`} className="lm-how-svg" role="img" aria-label={serverLabel}>{server}</svg>
        </li>
        <Path label="Return">{shared ? <>B only</> : null}</Path>
        <li className="lm-how-stage">
          <h3>Back to each client</h3>
          <svg viewBox={`0 0 160 ${backH}`} className="lm-how-svg lm-how-svg-back" role="img" aria-label={backLabel}>{back}</svg>
        </li>
      </ol>
    </section>
  );
}
