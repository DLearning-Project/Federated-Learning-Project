import { useCallback, useRef } from 'react';
import './digitwin.css';
import { useModuleState } from '../../app/AppStateContext';
import { PageHeader } from '../../components/Card';
import { BudgetCalculator } from './calculator/BudgetCalculator';
import { Details } from '../../components/Details';
import { DeveloperDrawer } from './dev/DeveloperDrawer';
import { HAS_SHARED_LEVEL, LEVELS, useLevel } from './levels';
import { useSimulation, useTwinConfig } from './state';
import { AdvancedView } from './views/AdvancedView';
import { BeginnerView } from './views/BeginnerView';
import { IntermediateView } from './views/IntermediateView';
import { GlossaryDrawer } from './viz/GlossaryDrawer';

/**
- Optional companion: the standalone dashboard (3D scene, full Tutor Mode) hosted separately.
- Paste its address here, e.g. 'https://your-project.vercel.app'. While this is empty, no link is shown.
 */
const COMPANION_URL = '';

const OBJECTIVES: Record<string, string[]> = {
  beginner: ['Name the four device constraints: compute, memory, bandwidth and energy.', 'Explain why the slowest device shapes a federated round.', 'Say what a digital twin is and what this one models.'],
  intermediate: ['Run a scenario and say which device class limits it.', 'Show how topology, precision and sparsity change traffic, time and accuracy.', 'Read the two matrices: who contributed each round, and who exchanges updates with whom.'],
  advanced: ['Design a fleet, limits and data setup that meet a goal.', 'Compare it with a baseline and judge each trade-off between cost and accuracy.', 'Justify the result using the evidence from the twin.'],
};

/**
- FL Foundations / Digital Twin: how a federated round behaves on a fleet of edge devices.
- Follows the shared level (Beginner / Intermediate / Advanced). The configured fleet and topology are
- kept in `state.ts` so the CNN and LoRA pathways can read them (see `useDigitalTwinHandoff`).
 */
export default function HardwarePage() {
  const [level, setLevel] = useLevel();
  const [tab, setTab] = useModuleState<'twin' | 'calc'>('dt.tab', 'twin');
  const [panel, setPanel] = useModuleState<'none' | 'dev' | 'glossary'>('dt.panel', 'none');
  const [config] = useTwinConfig();
  const result = useSimulation(config);
  const devRef = useRef<HTMLButtonElement>(null);
  const glossRef = useRef<HTMLButtonElement>(null);
  const l = LEVELS.find((x) => x.id === level) ?? LEVELS[0];
  const shown = tab === 'twin' ? panel : 'none';

  const open = (p: 'dev' | 'glossary') => {
    setPanel(p);
    window.setTimeout(() => document.getElementById('dt-drawer')?.focus(), 0);
  };
  const close = useCallback(() => {
    const was = panel;
    setPanel('none');
    (was === 'dev' ? devRef : glossRef).current?.focus();
  }, [panel, setPanel]);

  return (
    <div className={`page dt-module ${shown !== 'none' ? 'dt-wide' : ''}`}>
      <PageHeader
        eyebrow="FL Foundations / Digital Twin"
        accent="var(--accent-hardware)"
        title="Can this fleet afford a federated round?"
        lead="Federated clients are real devices with limited compute, memory, bandwidth and energy. This digital twin lets you see what those limits do to a round, what your choices cost, and what they buy in accuracy."
      />
      <div className="dt-sticky-header">
        <div className="dt-sticky-group">
          {!HAS_SHARED_LEVEL && tab === 'twin' && (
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
          <div className="segmented" role="group" aria-label="Digital twin sections">
            <button type="button" aria-pressed={tab === 'twin'} onClick={() => setTab('twin')}>
              Digital twin
            </button>
            <button type="button" aria-pressed={tab === 'calc'} onClick={() => setTab('calc')}>
              Device budget calculator
            </button>
          </div>
        </div>

        <div className="dt-sticky-actions">
          {tab === 'twin' && (
            <div className="btn-row">
              <button ref={glossRef} type="button" className="btn btn-secondary" aria-pressed={shown === 'glossary'} aria-expanded={shown === 'glossary'} aria-controls="dt-drawer" onClick={() => (shown === 'glossary' ? close() : open('glossary'))}>
                Glossary
              </button>
              <button ref={devRef} type="button" className="btn btn-secondary" aria-pressed={shown === 'dev'} aria-expanded={shown === 'dev'} aria-controls="dt-drawer" onClick={() => (shown === 'dev' ? close() : open('dev'))}>
                {'</>'} Developer view
              </button>
            </div>
          )}
          {tab === 'twin' && COMPANION_URL && (
            <a className="btn btn-secondary" href={COMPANION_URL} target="_blank" rel="noopener noreferrer">
              Open Full 3D Companion (Vercel) <span aria-hidden>↗</span>
              <span className="visually-hidden"> (opens in a new tab)</span>
            </a>
          )}
        </div>
      </div>
      <p className="small muted dt-tabnote">
        {tab === 'twin' ? 'The digital twin simulates a whole fleet of devices running federated rounds. Everything runs in your browser.' : 'The device budget calculator is a standalone single-device tool, so the Beginner / Intermediate / Advanced levels do not apply to it. It checks one device against a time and energy budget and needs the backend to be running.'}
      </p>

      <div className={`dt-layout ${shown !== 'none' ? 'with-dev' : ''}`}>
        <div className="dt-main">
          {tab === 'calc' ? (
            <BudgetCalculator />
          ) : (
            <>
              <section className="dt-intro" aria-label="About this level">
                <p>
                  <strong>
                    {l.label} · {l.bloom}.
                  </strong>{' '}
                  {l.doing}
                </p>
                <Details summary="What you will be able to do">
                  <ol className="dt-objectives">
                    {OBJECTIVES[level].map((o) => (
                      <li key={o}>{o}</li>
                    ))}
                  </ol>
                </Details>
              </section>
              {level === 'beginner' && <BeginnerView />}
              {level === 'intermediate' && <IntermediateView />}
              {level === 'advanced' && <AdvancedView />}
            </>
          )}
        </div>
        {shown === 'dev' && <DeveloperDrawer onClose={close} level={level} config={config} result={result} />}
        {shown === 'glossary' && <GlossaryDrawer onClose={close} />}
      </div>
    </div>
  );
}
