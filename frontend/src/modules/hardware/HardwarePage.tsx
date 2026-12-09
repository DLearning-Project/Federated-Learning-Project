import './digitwin.css';
import { useModuleState } from '../../app/AppStateContext';
import { PageHeader } from '../../components/Card';
import { BudgetCalculator } from './calculator/BudgetCalculator';
import { DeveloperDrawer } from './dev/DeveloperDrawer';
import { HAS_SHARED_LEVEL, LEVELS, useLevel } from './levels';
import { useSimulation, useTwinConfig } from './state';
import { AdvancedView } from './views/AdvancedView';
import { BeginnerView } from './views/BeginnerView';
import { IntermediateView } from './views/IntermediateView';

const OBJECTIVES: Record<string, string[]> = {
  beginner: ['Name the four device constraints: compute, memory, bandwidth and energy.', 'Explain why the slowest device shapes a federated round.', 'Say what a digital twin is and what this one models.'],
  intermediate: ['Run a scenario and say which device class limits it.', 'Show how topology, precision and sparsity change traffic and time.', 'Read the update matrix: why its shape changes from round to round.'],
  advanced: ['Design a fleet and limits that meet a goal.', 'Compare it with a baseline and judge each trade-off.', 'Justify the result using the evidence from the twin.'],
};

/**
 * The digital twin: how a federated round behaves on a fleet of edge devices.
 * Follows the shared level (Beginner / Intermediate / Advanced). The configured fleet and topology are
 * kept in `state.ts` so the CNN and LoRA pathways can read them (see `useDigitalTwinHandoff`).
 */
export default function HardwarePage() {
  const [level, setLevel] = useLevel();
  const [tab, setTab] = useModuleState<'twin' | 'calc'>('dt.tab', 'twin');
  const [dev, setDev] = useModuleState<boolean>('dt.dev', false);
  const [config] = useTwinConfig();
  const result = useSimulation(config);
  const l = LEVELS.find((x) => x.id === level) ?? LEVELS[0];

  return (
    <div className={`page dt-module ${dev ? 'dt-with-drawer' : ''}`}>
      <PageHeader
        eyebrow="Digital twin · Hardware-aware federated learning"
        accent="var(--accent-hardware)"
        title="Can this fleet afford a federated round?"
        lead="Federated clients are real devices with limited compute, memory, bandwidth and energy. This digital twin lets you see what those limits do to a round, and what the choices you make cost."
      />
      {!HAS_SHARED_LEVEL && (
        <div className="dt-levelbar">
          <span className="small muted">{l.bloom}</span>
          <div className="segmented" role="group" aria-label="Learning level">
            {LEVELS.map((x, k) => (
              <button key={x.id} type="button" aria-pressed={level === x.id} onClick={() => setLevel(x.id)}>
                {k + 1}. {x.label}
              </button>
            ))}
          </div>
        </div>
      )}
      <div className="dt-toolbar">
        <div className="segmented" role="group" aria-label="Digital twin sections">
          <button type="button" aria-pressed={tab === 'twin'} onClick={() => setTab('twin')}>
            Digital twin
          </button>
          <button type="button" aria-pressed={tab === 'calc'} onClick={() => setTab('calc')}>
            Device budget calculator
          </button>
        </div>
        {tab === 'twin' && (
          <button type="button" className="btn btn-secondary" aria-pressed={dev} aria-expanded={dev} onClick={() => setDev(!dev)}>
            {'</>'} Developer view
          </button>
        )}
      </div>

      {tab === 'calc' ? (
        <BudgetCalculator />
      ) : (
        <>
          <section className="dt-intro" aria-labelledby="dt-level-title">
            <span className="eyebrow">
              {l.label} · {l.bloom}
            </span>
            <h2 id="dt-level-title">{l.doing}</h2>
            <h3 style={{ fontSize: 'var(--text-control)' }}>By the end of this level you can:</h3>
            <ol className="dt-objectives">
              {OBJECTIVES[level].map((o) => (
                <li key={o}>{o}</li>
              ))}
            </ol>
          </section>
          {level === 'beginner' && <BeginnerView />}
          {level === 'intermediate' && <IntermediateView />}
          {level === 'advanced' && <AdvancedView />}
        </>
      )}
      <DeveloperDrawer open={dev && tab === 'twin'} onClose={() => setDev(false)} level={level} config={config} result={result} />
    </div>
  );
}
