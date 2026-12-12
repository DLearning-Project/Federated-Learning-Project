import { useEffect, useState } from 'react';
import type { DtLevel } from '../levels';
import connectivitySrc from '../viz/ConnectivityView.tsx?raw';
import explorerSrc from '../viz/Explorer.tsx?raw';
import roundChartsSrc from '../viz/RoundCharts.tsx?raw';
import datasetsSrc from '../engine/datasets.ts?raw';
import devicesSrc from '../engine/devices.ts?raw';
import matrixSrc from '../engine/matrix.ts?raw';
import simulateSrc from '../engine/simulate.ts?raw';
import matrixViewSrc from '../viz/MatrixView.tsx?raw';
import topologySrc from '../viz/TopologyGraph.tsx?raw';
import { CLASSES, DEVICES, SERVER } from '../engine/devices';
import { DATASETS } from '../engine/datasets';
import { MODELS, modelParams } from '../engine/matrix';
import { HORIZON, REFERENCE_FLEET, type SimResult, type TwinConfig } from '../engine/simulate';
import { toHandoff } from '../state';

const FILES = [
  { id: 'simulate', name: 'engine/simulate.ts', note: 'The round simulation: time, energy, traffic, who is late, and the accuracy projection.', src: simulateSrc },
  { id: 'matrix', name: 'engine/matrix.ts', note: 'Update tensor shapes and sizes, FedAvg weights, and the exchange (mixing) matrix.', src: matrixSrc },
  { id: 'datasets', name: 'engine/datasets.ts', note: 'Non-IID partition and the accuracy curve, ported from the dashboard.', src: datasetsSrc },
  { id: 'devices', name: 'engine/devices.ts', note: 'Device specs and topologies.', src: devicesSrc },
  { id: 'matrixview', name: 'viz/MatrixView.tsx', note: 'How the participation matrix and the stacked update are drawn from the results.', src: matrixViewSrc },
  { id: 'connectivity', name: 'viz/ConnectivityView.tsx', note: 'How the exchange matrix is drawn.', src: connectivitySrc },
  { id: 'topology', name: 'viz/TopologyGraph.tsx', note: 'How the topology SVG is laid out.', src: topologySrc },
  { id: 'explorer', name: 'viz/Explorer.tsx', note: 'The views of a run: network, participation matrix, cost and accuracy.', src: explorerSrc },
  { id: 'charts', name: 'viz/RoundCharts.tsx', note: 'The per-round charts and the accuracy curve.', src: roundChartsSrc },
] as const;

const DEFAULT_FILE: Record<DtLevel, (typeof FILES)[number]['id']> = { beginner: 'devices', intermediate: 'matrixview', advanced: 'simulate' };

type Tab = 'code' | 'state' | 'params';
type Source = 'fleet.js' | 'datasets.js' | 'adjusted' | 'assumption';
const SOURCE_TEXT: Record<Source, string> = {
  'fleet.js': 'From your dashboard (fleet.js)',
  'datasets.js': 'From your dashboard (datasets.js)',
  adjusted: 'Dashboard value, adjusted',
  assumption: 'Simulation assumption',
};

interface Row {
  name: string;
  value: string;
  src: Source;
  note?: string;
}

/** Every parameter that shapes the results, and where it comes from. Nothing here is a measurement of real hardware. */
function provenance(): Row[] {
  const rows: Row[] = [];
  CLASSES.forEach((k) => {
    const d = DEVICES[k];
    rows.push({ name: `${d.label}: power while training`, value: `${d.trainPowerW} W`, src: 'fleet.js', note: 'midpoint of the dashboard’s power range' });
    rows.push({ name: `${d.label}: usable link`, value: `${d.linkMbps} Mbps`, src: 'adjusted', note: 'dashboard link speed (10 GbE; 0.6 Gbps Wi-Fi for the Nano), scaled to a usable rate' });
    rows.push({ name: `${d.label}: time per epoch vs RTX`, value: `${d.slowdown}×`, src: 'assumption', note: 'only the ordering follows the dashboard’s TOPS figures' });
    rows.push({ name: `${d.label}: memory`, value: `${d.memGb} GB`, src: 'assumption', note: 'public spec-sheet size, not in the dashboard' });
    rows.push({ name: `${d.label}: radio power`, value: `${d.radioPowerW} W`, src: 'assumption' });
    rows.push({ name: `${d.label}: chance offline per round`, value: `${Math.round(d.offlineP * 100)}%`, src: 'assumption' });
  });
  rows.push({ name: 'Server merge time', value: `${SERVER.baseMs} ms + ${SERVER.perClientMs} ms per client`, src: 'fleet.js', note: 'Jetson AGX Orin server, centralized topologies only' });
  rows.push({ name: 'Traffic per client by topology', value: 'Star 2×, Tree 2× (+ relay), Ring 2(N−1)/N, Mesh N−1', src: 'assumption', note: 'times the update size; follows the dashboard’s tutor text' });
  MODELS.forEach((m) => rows.push({ name: `Model: ${m.label}`, value: `${modelParams(m).toLocaleString()} values, ${m.epochSecRtx} s/epoch on RTX, ${m.trainMemGb} GB to train`, src: 'assumption', note: 'layer shapes are illustrative' }));
  Object.values(DATASETS).forEach((d) => rows.push({ name: `Task: ${d.label}`, value: `${d.train.toLocaleString()} samples, accuracy ${d.acc.floor}% → ${d.acc.ceil}%, τ = ${d.acc.tau}`, src: 'datasets.js' }));
  rows.push({ name: 'Effect of non-IID α on accuracy', value: 'ceiling − 0.6 / (α + 0.2); τ × min(2.5, 1 + 0.15 / α)', src: 'datasets.js' });
  rows.push({ name: 'Progress per round', value: 'participation × epoch effect × compression effect', src: 'assumption', note: 'epoch and compression multipliers are mine' });
  rows.push({ name: 'Data share and local training time', value: `scaled to an even split over ${REFERENCE_FLEET} devices`, src: 'assumption' });
  rows.push({ name: 'Projection horizon, timing jitter', value: `${HORIZON} rounds, ±10%`, src: 'assumption' });
  return rows;
}

/** Developer view: the live state, where every parameter comes from, and the real source of the visualization logic. */
export function DeveloperDrawer({ onClose, level, config, result }: { onClose: () => void; level: DtLevel; config: TwinConfig; result: SimResult }) {
  const [tab, setTab] = useState<Tab>('code');
  const [file, setFile] = useState<string | null>(null);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose();
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);

  const current = FILES.find((f) => f.id === (file ?? DEFAULT_FILE[level])) ?? FILES[0];
  const handoff = toHandoff(config, result);

  return (
    <aside id="dt-drawer" className="dt-drawer" aria-label="Developer view" tabIndex={-1}>
      <div className="dt-drawer-head">
        <strong>Developer view</strong>
        <button type="button" className="btn btn-ghost" onClick={onClose} aria-label="Close developer view (Escape)">
          Close
        </button>
      </div>
      <div className="segmented" role="group" aria-label="Developer view sections">
        {(['code', 'state', 'params'] as Tab[]).map((t) => (
          <button key={t} type="button" aria-pressed={tab === t} onClick={() => setTab(t)}>
            {t === 'code' ? 'Code' : t === 'state' ? 'State' : 'Parameters'}
          </button>
        ))}
      </div>

      {tab === 'code' && (
        <>
          <label>
            <span className="field-label">File</span>
            <select className="input" value={current.id} onChange={(e) => setFile(e.target.value)}>
              {FILES.map((f) => (
                <option key={f.id} value={f.id}>
                  {f.name}
                </option>
              ))}
            </select>
          </label>
          <p className="small muted">{current.note} This is the actual source the page runs.</p>
          <pre className="dt-pre" tabIndex={0}>
            <code>{current.src}</code>
          </pre>
        </>
      )}
      {tab === 'state' && (
        <>
          <p className="small muted">
            The configured fleet and topology, exactly as another pathway receives it through <code>useDigitalTwinHandoff()</code>.
          </p>
          <pre className="dt-pre" tabIndex={0}>
            <code>{JSON.stringify(handoff, null, 2)}</code>
          </pre>
          <details>
            <summary>Full configuration</summary>
            <pre className="dt-pre" tabIndex={0}>
              <code>{JSON.stringify(config, null, 2)}</code>
            </pre>
          </details>
        </>
      )}
      {tab === 'params' && (
        <>
          <p className="small muted">
            Where each number comes from. Change the values in <code>engine/devices.ts</code>, <code>matrix.ts</code> and <code>datasets.ts</code>. Nothing here is a measurement of real hardware.
          </p>
          <div className="dt-grid-wrap">
            <table className="dt-table dt-prov">
              <thead>
                <tr>
                  <th scope="col">Parameter</th>
                  <th scope="col">Value</th>
                  <th scope="col">Source</th>
                </tr>
              </thead>
              <tbody>
                {provenance().map((r) => (
                  <tr key={r.name}>
                    <th scope="row">{r.name}</th>
                    <td>
                      {r.value}
                      {r.note && <span className="small muted"> · {r.note}</span>}
                    </td>
                    <td>
                      <span className={`dt-tag ${r.src === 'assumption' ? 'assume' : ''}`}>{SOURCE_TEXT[r.src]}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="small">
            <strong>Time per client:</strong> epoch time × slowdown × epochs × data share × power throttle × jitter, plus sending time (traffic factor × update size ÷ bandwidth). <strong>Round time:</strong> the slowest on-time client, or the deadline if anyone is late, plus server merge time.
          </p>
        </>
      )}
    </aside>
  );
}
