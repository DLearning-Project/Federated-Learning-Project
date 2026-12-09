import { useState } from 'react';
import type { DtLevel } from '../levels';
import devicesSrc from '../engine/devices.ts?raw';
import matrixSrc from '../engine/matrix.ts?raw';
import simulateSrc from '../engine/simulate.ts?raw';
import matrixViewSrc from '../viz/MatrixView.tsx?raw';
import topologySrc from '../viz/TopologyGraph.tsx?raw';
import { MODELS } from '../engine/matrix';
import { DEVICES } from '../engine/devices';
import type { SimResult, TwinConfig } from '../engine/simulate';
import { toHandoff } from '../state';

const FILES = [
  { id: 'simulate', name: 'engine/simulate.ts', note: 'The round simulation: time, energy, traffic, who is late.', src: simulateSrc },
  { id: 'matrix', name: 'engine/matrix.ts', note: 'Update tensor shapes, sizes and FedAvg weights.', src: matrixSrc },
  { id: 'devices', name: 'engine/devices.ts', note: 'Device specs and topologies.', src: devicesSrc },
  { id: 'matrixview', name: 'viz/MatrixView.tsx', note: 'How the matrix visual is drawn from the results.', src: matrixViewSrc },
  { id: 'topology', name: 'viz/TopologyGraph.tsx', note: 'How the topology SVG is laid out.', src: topologySrc },
] as const;

const DEFAULT_FILE: Record<DtLevel, (typeof FILES)[number]['id']> = { beginner: 'devices', intermediate: 'matrix', advanced: 'simulate' };

type Tab = 'state' | 'params' | 'code';

/** Developer view: the live state, the parameters behind it, and the real source of the visualization logic. */
export function DeveloperDrawer({ open, onClose, level, config, result }: { open: boolean; onClose: () => void; level: DtLevel; config: TwinConfig; result: SimResult }) {
  const [tab, setTab] = useState<Tab>('code');
  const [file, setFile] = useState<string | null>(null);
  if (!open) return null;
  const current = FILES.find((f) => f.id === (file ?? DEFAULT_FILE[level])) ?? FILES[0];
  const handoff = toHandoff(config, result);

  return (
    <aside className="dt-drawer" aria-label="Developer view">
      <div className="dt-drawer-head">
        <strong>Developer view</strong>
        <button type="button" className="btn btn-ghost" onClick={onClose} aria-label="Close developer view">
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
          <p className="small muted">The configured fleet and topology, exactly as another pathway receives it through <code>useDigitalTwinHandoff()</code>.</p>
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
          <p className="small muted">Simulation parameters. Change them in <code>engine/devices.ts</code> and <code>engine/matrix.ts</code>; all values are illustrative.</p>
          <pre className="dt-pre" tabIndex={0}>
            <code>
              {JSON.stringify(
                {
                  devices: Object.fromEntries(Object.entries(DEVICES).map(([k, d]) => [k, { trainPowerW: d.trainPowerW, slowdown: d.slowdown, memGb: d.memGb, linkMbps: d.linkMbps, offlineP: d.offlineP }])),
                  models: MODELS.map((m) => ({ id: m.id, epochSecRtx: m.epochSecRtx, trainMemGb: m.trainMemGb, layers: m.layers.map((l) => `${l.name} [${l.shape.join(',')}] x${l.count}`) })),
                  timePerClient: 'train = epochSecRtx × slowdown × epochs × powerThrottle × jitter; comm = factor × updateBytes × 8 / bandwidth',
                  roundTime: 'max(slowest on-time client, deadline if anyone is late) + server aggregation',
                },
                null,
                2,
              )}
            </code>
          </pre>
        </>
      )}
    </aside>
  );
}
