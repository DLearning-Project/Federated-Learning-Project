import { useState } from 'react';
import { Card } from '../../../components/Card';
import { Details } from '../../../components/Details';
import { Quiz } from '../../../components/Quiz';
import { StatGrid } from '../../../components/Results';
import { CLASSES, DEVICES, type DeviceClass } from '../engine/devices';
import { CHECKS, CONCEPTS } from '../engine/lessons';
import { BASE_CONFIG } from '../engine/presets';
import { fmtBytes, fmtCount, MODELS, modelById, modelParams } from '../engine/matrix';
import { simulate } from '../engine/simulate';
import { useLevel } from '../levels';
import { ConceptDiagram } from '../viz/ConceptDiagrams';
import { Stepper, type Step } from '../viz/Stepper';
import { Term } from '../viz/Term';

const CONSTRAINTS = [
  { name: 'Compute', body: 'How fast it can train', cell: (c: DeviceClass) => `${DEVICES[c].slowdown}× the time` },
  { name: 'Memory', body: 'Whether the model fits at all', cell: (c: DeviceClass) => `${DEVICES[c].memGb} GB` },
  { name: 'Bandwidth', body: 'How fast it can send and receive', cell: (c: DeviceClass) => `${DEVICES[c].linkMbps} Mbps` },
  { name: 'Energy', body: 'Power drawn while training', cell: (c: DeviceClass) => `${DEVICES[c].trainPowerW} W` },
];

/** One question at a time, using the team's Quiz card. */
function Checks() {
  const [i, setI] = useState(0);
  const c = CHECKS[i];
  return (
    <div className="dt-checks">
      <p className="small muted">
        Question {i + 1} of {CHECKS.length}
      </p>
      <Quiz key={i} question={c.q} options={c.options.map((label, k) => ({ id: String(k), label, correct: k === c.answer, feedback: k === c.answer ? 'Correct.' : 'Not this one.' }))} explanation={c.why} />
      <div className="btn-row">
        <button type="button" className="btn btn-secondary" disabled={i === 0} onClick={() => setI(i - 1)}>
          ← Previous question
        </button>
        <button type="button" className="btn btn-secondary" disabled={i === CHECKS.length - 1} onClick={() => setI(i + 1)}>
          Next question →
        </button>
      </div>
    </div>
  );
}

/** Try one device: how long a round takes it, and where the time goes. */
function TryOneDevice() {
  const [cls, setCls] = useState<DeviceClass>('nano');
  const [modelId, setModelId] = useState('cnn-small');
  const model = modelById(modelId);
  // One device of the chosen class inside the starter fleet, in the first round where it is online and no deadline applies.
  const demo = simulate({ ...BASE_CONFIG, modelId, rounds: 6, seed: 7, limits: { ...BASE_CONFIG.limits, deadlineS: 1e6 } });
  const idx = demo.clients.findIndex((c) => c.cls === cls);
  const one = demo.rounds.map((r) => r.cells[idx]).find((c) => c.status !== 'offline') ?? demo.rounds[0].cells[idx];
  const total = one.trainS + one.commS || 1;
  return (
    <Card title="Try one device" subtitle="One device inside a 12-device starter fleet, over a fast link.">
      <div className="dt-controls">
        <label>
          <span className="field-label">Device</span>
          <select className="input" value={cls} onChange={(e) => setCls(e.target.value as DeviceClass)}>
            {CLASSES.map((k) => (
              <option key={k} value={k}>
                {DEVICES[k].label}
              </option>
            ))}
          </select>
        </label>
        <label>
          <span className="field-label">Model it trains</span>
          <select className="input" value={modelId} onChange={(e) => setModelId(e.target.value)}>
            {MODELS.map((m) => (
              <option key={m.id} value={m.id}>
                {m.label}
              </option>
            ))}
          </select>
        </label>
      </div>
      <p className="small muted">{model.blurb}</p>
      <div className="dt-split" role="img" aria-label={`Training ${one.trainS.toFixed(0)} seconds, sending ${one.commS.toFixed(1)} seconds`}>
        <span style={{ width: `${(100 * one.trainS) / total}%`, background: 'var(--color-ink)' }} />
        <span style={{ width: `${(100 * one.commS) / total}%`, background: 'var(--color-orange)' }} />
      </div>
      <ul className="legend">
        <li>
          <span className="swatch" style={{ background: 'var(--color-ink)' }} /> Training {one.trainS.toFixed(0)} s
        </li>
        <li>
          <span className="swatch" style={{ background: 'var(--color-orange)' }} /> Sending the <Term id="update">update</Term> {one.commS.toFixed(1)} s
        </li>
      </ul>
      <StatGrid
        stats={[
          { label: 'Model size', value: `${fmtCount(modelParams(model))} values` },
          { label: 'Update sent', value: fmtBytes(demo.updateBytes) },
          { label: 'Energy', value: `${one.energyWh.toFixed(2)} Wh` },
        ]}
      />
    </Card>
  );
}

/** Beginner (Remember & Understand): four short pages, read and look, then try one device. */
export function BeginnerView() {
  const [, setLevel] = useLevel();

  const steps: Step[] = [
    {
      id: 'what',
      title: 'What and why',
      intro: 'Federated learning assumes many devices can each do a share of the work. Hardware-aware FL asks what that share really costs on the machines you have.',
      content: (
        <>
          <div className="grid-2" style={{ alignItems: 'start' }}>
            <Card title="Why the devices matter" variant="inset">
              <p>
                In a lab, every machine is fast and well connected. At the edge (cameras, field sensors, small robots) devices differ a lot. The coordinator waits for the slowest one in each <Term id="round">round</Term>, so a few weak devices (<Term id="straggler">stragglers</Term>) can slow or even stop the whole system.
              </p>
            </Card>
            <Card title="What the digital twin is" variant="inset">
              <p>
                A <strong>digital twin</strong> is a simulated copy of a real system that you can experiment on safely. Here it is a fleet of edge devices running federated rounds. The numbers are illustrative, but the reasoning is the same you would use on real hardware.
              </p>
            </Card>
          </div>
          <Card title="Who benefits">
            <ul className="prose">
              <li><strong>Teams running edge fleets</strong> can check whether a training plan fits their devices before deploying it.</li>
              <li><strong>Researchers</strong> get realistic assumptions about stragglers and dropouts instead of an idealised network.</li>
              <li><strong>Learners</strong> see why “just add more clients” is not free.</li>
            </ul>
          </Card>
        </>
      ),
    },
    {
      id: 'constraints',
      title: 'Four constraints',
      intro: 'Every device has the same four limits. Any one of them can decide whether it finishes its round on time.',
      content: (
        <div className="grid-2" style={{ alignItems: 'start' }}>
          <Card title="The limits of each device" subtitle="Illustrative values; the Developer view shows where each comes from.">
            <div className="dt-grid-wrap">
              <table className="dt-table">
                <thead>
                  <tr>
                    <th scope="col">Constraint</th>
                    {CLASSES.map((k) => (
                      <th key={k} scope="col">
                        <span className="dt-dot sm" style={{ background: DEVICES[k].fill }} aria-hidden>
                          {DEVICES[k].letter}
                        </span>{' '}
                        {DEVICES[k].label.replace('Jetson ', '')}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {CONSTRAINTS.map((c) => (
                    <tr key={c.name}>
                      <th scope="row">
                        {c.name}
                        <span className="small muted dt-block">{c.body}</span>
                      </th>
                      {CLASSES.map((k) => (
                        <td key={k}>{c.cell(k)}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
          <TryOneDevice />
        </div>
      ),
    },
    {
      id: 'ideas',
      title: 'Four ideas',
      intro: 'Open each one. The analogy comes first; the formal version waits for the Advanced level.',
      content: (
        <div className="dt-concepts">
          {CONCEPTS.map((c, i) => (
            <Details key={c.id} summary={c.title} defaultOpen={i === 0}>
              <div className="dt-concept-body">
                <ConceptDiagram id={c.id} />
                <div>
                  <p>
                    <em>{c.analogy}</em>
                  </p>
                  <p>{c.plain}</p>
                  <ul className="prose">
                    {c.points.map((p) => (
                      <li key={p}>{p}</li>
                    ))}
                  </ul>
                </div>
              </div>
            </Details>
          ))}
        </div>
      ),
    },
    {
      id: 'check',
      title: 'Check yourself',
      intro: 'Five short questions on what you have just read. Stuck on a word? The Glossary button is at the top right.',
      content: <Checks />,
    },
  ];

  return (
    <Stepper
      steps={steps}
      storageKey="dt.step.beginner"
      footer={
        <button type="button" className="btn btn-primary" onClick={() => setLevel('intermediate')}>
          Continue to Intermediate →
        </button>
      }
    />
  );
}
