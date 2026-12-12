import { useEffect, useState } from 'react';
import { useModuleState } from '../../../app/AppStateContext';
import { Card } from '../../../components/Card';
import { StatGrid } from '../../../components/Results';
import type { DeviceClass } from '../engine/devices';
import { fmtBytes } from '../engine/matrix';
import type { SimResult, TwinConfig } from '../engine/simulate';
import { newSeed, useTwinConfig } from '../state';
import { ConnectivityView } from './ConnectivityView';
import { MatrixView, type Selection } from './MatrixView';
import { AccuracyCurve, RoundCharts } from './RoundCharts';
import { Term } from './Term';
import { TopologyGraph } from './TopologyGraph';

/** Late-or-out-of-memory counts per device class, used for predictions and prompts. */
export function failuresByClass(result: SimResult): Record<DeviceClass, number> {
  const out: Record<DeviceClass, number> = { rtx: 0, agx: 0, nano: 0 };
  result.rounds.forEach((r) => r.cells.forEach((c, i) => c.status !== 'ok' && c.status !== 'offline' && (out[result.clients[i].cls] += 1)));
  return out;
}

export const fmtDuration = (s: number): string => (s >= 3600 ? `${(s / 3600).toFixed(1)} h` : s >= 90 ? `${Math.round(s / 60)} min` : `${Math.round(s)} s`);

export type StatKey = 'part' | 'time' | 'energy' | 'size' | 'traffic' | 'acc';

/** Headline numbers for the current setup. Pass `keys` to show only some of them. */
export function StatsRow({ config, result, keys = ['part', 'time', 'energy', 'size'] }: { config: TwinConfig; result: SimResult; keys?: StatKey[] }) {
  const t = result.totals;
  const r = Math.max(1, config.rounds);
  const all: Record<StatKey, { label: string; value: string; note?: string }> = {
    part: { label: 'Clients contributing', value: `${Math.round(t.participation * 100)}%`, note: 'average per round' },
    time: { label: 'Round time', value: `${(t.timeS / r).toFixed(0)} s`, note: `deadline ${config.limits.deadlineS} s` },
    energy: { label: 'Energy per round', value: `${(t.energyWh / r).toFixed(1)} Wh` },
    size: { label: 'Update size', value: fmtBytes(result.updateBytes), note: 'per client' },
    traffic: { label: 'Traffic into server', value: `${(t.serverMB / r).toFixed(0)} MB`, note: 'per round' },
    acc: { label: 'Projected accuracy', value: `${result.projection.accuracyAtHorizon.toFixed(1)}%`, note: 'after 100 rounds, simulated' },
  };
  return <StatGrid stats={keys.map((k) => all[k])} />;
}

/** The selected client and round, shared by every view of the run. */
export function useSelection(result: SimResult): [Selection, (s: Selection) => void] {
  const [sel, setSel] = useModuleState<Selection>('dt.sel', { client: 0, round: 1 });
  const safe: Selection = { client: Math.min(sel.client, Math.max(0, result.clients.length - 1)), round: Math.min(sel.round, Math.max(1, result.rounds.length)) };
  return [safe, setSel];
}

/** Round slider with play, shared by the network and the matrix views. */
export function RoundControl({ rounds, sel, setSel }: { rounds: number; sel: Selection; setSel: (s: Selection) => void }) {
  const [playing, setPlaying] = useState(false);
  useEffect(() => {
    if (!playing) return undefined;
    const id = window.setInterval(() => setSel({ ...sel, round: sel.round >= rounds ? 1 : sel.round + 1 }), 900);
    return () => window.clearInterval(id);
  }, [playing, rounds, sel, setSel]);
  return (
    <div className="dt-controls">
      <label className="dt-grow">
        <span className="field-label">Round {sel.round} of {rounds}</span>
        <input type="range" min={1} max={rounds} value={sel.round} onChange={(e) => setSel({ ...sel, round: Number(e.target.value) })} aria-valuetext={`Round ${sel.round}`} />
      </label>
      <button type="button" className="btn btn-secondary" onClick={() => setPlaying((v) => !v)}>
        {playing ? 'Pause' : 'Play rounds'}
      </button>
    </div>
  );
}

const Empty = () => <p className="muted">Add at least one device to see this view.</p>;

/** The fleet as a network, or as an exchange matrix (who talks to whom). One at a time. */
export function NetworkPanel({
  config,
  result,
  fixedView,
  matrixTabLabel = 'Connection map',
  matrixTitle = 'Communication links (who can talk to whom)',
}: {
  config: TwinConfig;
  result: SimResult;
  fixedView?: 'network' | 'matrix';
  matrixTabLabel?: string;
  matrixTitle?: string;
}) {
  const [, setConfig] = useTwinConfig();
  const [sel, setSel] = useSelection(result);
  const [chosen, setView] = useState<'network' | 'matrix'>('network');
  const view = fixedView ?? chosen;
  if (!result.clients.length) return <Empty />;
  return (
    <Card title={view === 'matrix' ? matrixTitle : 'Fleet and topology'}>
      {!fixedView && (
        <div className="dt-viewtabs">
          <div className="segmented" role="group" aria-label="View">
            <button type="button" aria-pressed={view === 'network'} onClick={() => setView('network')}>
              Network
            </button>
            <button type="button" aria-pressed={view === 'matrix'} onClick={() => setView('matrix')}>
              {matrixTabLabel}
            </button>
          </div>
        </div>
      )}
      {view === 'network' ? (
        <>
          <RoundControl rounds={config.rounds} sel={sel} setSel={setSel} />
          <TopologyGraph config={config} result={result} round={sel.round} />
          <p className="small muted">
            Which devices go <Term id="offline">offline</Term> or run slow is drawn at random but fixed (draw #{config.seed}), so the same setup gives the same result until you re-roll.{' '}
            <button type="button" className="btn btn-secondary dt-inline-btn" onClick={() => setConfig((c) => ({ ...c, seed: newSeed() }))}>
              Re-roll dropouts
            </button>
          </p>
        </>
      ) : (
        <ConnectivityView config={config} result={result} selected={sel} onSelect={setSel} />
      )}
    </Card>
  );
}

/** Who contributed in each round, and the shape of the stacked update. */
export function ParticipationPanel({
  config,
  result,
  title = 'Round-by-round participation & update shape',
  subtitle = 'Each cell is one device in one round—select a cell to inspect its training time, energy, and samples.',
}: {
  config: TwinConfig;
  result: SimResult;
  title?: string;
  subtitle?: string;
}) {
  const [sel, setSel] = useSelection(result);
  if (!result.clients.length) return <Empty />;
  return (
    <Card title={title} subtitle={subtitle}>
      <RoundControl rounds={config.rounds} sel={sel} setSel={setSel} />
      <MatrixView config={config} result={result} selected={sel} onSelect={setSel} />
    </Card>
  );
}

/** What each round costs, and what the rounds buy in accuracy. */
export function CostAccuracyPanel({ config, result, baseline }: { config: TwinConfig; result: SimResult; baseline?: SimResult }) {
  const [sel, setSel] = useSelection(result);
  if (!result.clients.length) return <Empty />;
  const p = result.projection;
  return (
    <div className="grid-2" style={{ alignItems: 'start' }}>
      <Card title="Across rounds" subtitle="Select a bar to jump to that round.">
        <RoundCharts config={config} result={result} round={sel.round} onSelect={(r) => setSel({ ...sel, round: r })} />
      </Card>
      <Card title="What the rounds buy: projected accuracy" subtitle={`${config.dataset.toUpperCase()}, α = ${config.alpha}`}>
        <AccuracyCurve result={result} baseline={baseline} />
        <ul className="prose small">
          <li>
            After 100 rounds: <strong>{p.accuracyAtHorizon.toFixed(1)}%</strong> (<Term id="ceiling" /> {p.params.ceil.toFixed(1)}%).
          </li>
          <li>
            {p.roundsToTarget === null
              ? `The ${p.target}% target cannot be reached: this data’s ceiling is ${p.params.ceil.toFixed(1)}%.`
              : `To reach ${p.target}%: about ${Math.ceil(p.roundsToTarget)} rounds, ${fmtDuration(p.timeToTargetS ?? 0)} and ${(p.energyToTargetWh ?? 0).toFixed(0)} Wh.`}
          </li>
        </ul>
        <p className="small muted">
          Each round moves the model forward by how much of the data took part (<Term id="participation" />), the local epochs, and how much the <Term id="updateSize">update</Term> was compressed. This is the <Term id="projection" />.
        </p>
      </Card>
    </div>
  );
}

type ExplorerTab = 'network' | 'exchange' | 'matrix' | 'cost';

/** All the evidence views behind tabs, so only one is on screen at a time. */
export function ExplorerTabs({ config, result, baseline }: { config: TwinConfig; result: SimResult; baseline?: SimResult }) {
  const [tab, setTab] = useState<ExplorerTab>('network');
  return (
    <div className="dt-explorer">
      <div className="segmented" role="group" aria-label="Evidence views">
        <button type="button" aria-pressed={tab === 'network'} onClick={() => setTab('network')}>
          Network
        </button>
        <button type="button" aria-pressed={tab === 'exchange'} onClick={() => setTab('exchange')}>
          Connection map
        </button>
        <button type="button" aria-pressed={tab === 'matrix'} onClick={() => setTab('matrix')}>
          Round outcomes
        </button>
        <button type="button" aria-pressed={tab === 'cost'} onClick={() => setTab('cost')}>
          Cost and accuracy
        </button>
      </div>
      {tab === 'network' && <NetworkPanel config={config} result={result} fixedView="network" />}
      {tab === 'exchange' && <NetworkPanel config={config} result={result} fixedView="matrix" />}
      {tab === 'matrix' && <ParticipationPanel config={config} result={result} />}
      {tab === 'cost' && <CostAccuracyPanel config={config} result={result} baseline={baseline} />}
    </div>
  );
}
