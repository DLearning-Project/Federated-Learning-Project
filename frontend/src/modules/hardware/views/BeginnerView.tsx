import { useState } from 'react';
import { useLevel } from '../levels';
import { Card, Section } from '../../../components/Card';
import { Quiz } from '../../../components/Quiz';
import { StatGrid } from '../../../components/Results';
import { CLASSES, DEVICES, type DeviceClass } from '../engine/devices';
import { fmtBytes, MODELS, modelById, modelParams, fmtCount } from '../engine/matrix';
import { BASE_CONFIG } from '../engine/presets';
import { simulate } from '../engine/simulate';

const CONSTRAINTS = [
  { name: 'Compute', body: 'How fast a device can train. A Nano needs roughly nine times as long as a desktop GPU for the same local epoch.', field: (c: DeviceClass) => `${DEVICES[c].slowdown}× time per epoch` },
  { name: 'Memory', body: 'Training needs room for the model and its working data. If it does not fit, the device cannot take part at all.', field: (c: DeviceClass) => `${DEVICES[c].memGb} GB` },
  { name: 'Bandwidth', body: 'Every round the device sends an update and receives the new model. A slow link turns that into waiting.', field: (c: DeviceClass) => `${DEVICES[c].linkMbps} Mbps usable` },
  { name: 'Energy', body: 'Training and radio use power. On battery or in a hot cabinet that is a hard limit, not a detail.', field: (c: DeviceClass) => `${DEVICES[c].trainPowerW} W while training` },
];

/** Beginner (Remember & Understand): read, look, and try one device. */
export function BeginnerView() {
  const [, setLevel] = useLevel();
  const [cls, setCls] = useState<DeviceClass>('nano');
  const [modelId, setModelId] = useState('cnn-small');
  const model = modelById(modelId);
  // One device, one round, no deadline pressure: what does a single round cost it?
  const one = simulate({ ...BASE_CONFIG, counts: { rtx: 0, agx: 0, nano: 0, [cls]: 1 }, modelId, rounds: 1, seed: 7, limits: { ...BASE_CONFIG.limits, deadlineS: 1e6 } }).rounds[0].cells[0];
  const total = one.trainS + one.commS || 1;

  return (
    <>
      <Section title="What is hardware-aware federated learning?" intro="Federated learning assumes many devices can each do a share of the work. Hardware-aware FL asks what that share really costs on the machines you have.">
        <div className="grid-2" style={{ alignItems: 'start' }}>
          <Card title="Why the devices matter" variant="inset">
            <p>
              In a lab, every machine is fast and well connected. At the edge (cameras, field sensors, small robots) devices differ a lot. The coordinator has to wait for the slowest one in each round, so a few weak
              devices can slow or even stop the whole system.
            </p>
          </Card>
          <Card title="What the digital twin is" variant="inset">
            <p>
              A <strong>digital twin</strong> is a simulated copy of a real system that you can experiment on safely. Here it is a fleet of edge devices running federated rounds. Its numbers are illustrative, but the
              reasoning they teach is the same one you would use on real hardware.
            </p>
          </Card>
        </div>
      </Section>

      <Section title="Four constraints every device has" intro="Each one can decide whether a device finishes its round on time.">
        <div className="grid-2">
          {CONSTRAINTS.map((c) => (
            <Card key={c.name} title={c.name} subtitle="Per device class">
              <p className="small">{c.body}</p>
              <ul className="dt-specs">
                {CLASSES.map((k) => (
                  <li key={k}>
                    <span className="dt-dot sm" style={{ background: DEVICES[k].fill }} aria-hidden>
                      {DEVICES[k].letter}
                    </span>{' '}
                    {DEVICES[k].label}: <strong>{c.field(k)}</strong>
                  </li>
                ))}
              </ul>
            </Card>
          ))}
        </div>
      </Section>

      <Section title="Try one device" intro="Pick a device and a model. See how long one round takes it, and where that time goes.">
        <Card>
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
              <span className="swatch" style={{ background: 'var(--color-orange)' }} /> Sending the update {one.commS.toFixed(1)} s
            </li>
          </ul>
          <StatGrid
            stats={[
              { label: 'Model size', value: `${fmtCount(modelParams(model))} values` },
              { label: 'Update sent', value: fmtBytes(simulate({ ...BASE_CONFIG, counts: { rtx: 1, agx: 0, nano: 0 }, modelId, rounds: 1 }).updateBytes) },
              { label: 'Energy for the round', value: `${one.energyWh.toFixed(2)} Wh` },
            ]}
          />
        </Card>
      </Section>

      <Section title="Who benefits">
        <ul className="prose">
          <li><strong>Teams running edge fleets</strong> can check whether a training plan fits their devices before deploying it.</li>
          <li><strong>Researchers</strong> get realistic assumptions about stragglers and dropouts instead of an idealised network.</li>
          <li><strong>Learners</strong> see why “just add more clients” is not free.</li>
        </ul>
      </Section>

      <Section title="What you will see and do next">
        <ol className="dt-steps">
          <li>
            <h3>Intermediate: apply &amp; analyze</h3>
            <p className="small muted">Run ready-made scenarios, watch the topology, and open the matrix to see how each update’s shape and presence change from round to round.</p>
          </li>
          <li>
            <h3>Advanced: evaluate &amp; create</h3>
            <p className="small muted">Build your own fleet and limits, compare it with a baseline, and explain the trade-offs using the evidence the twin gives you.</p>
          </li>
        </ol>
        <div className="btn-row">
          <button type="button" className="btn btn-primary" onClick={() => setLevel('intermediate')}>
            Continue to Intermediate →
          </button>
        </div>
      </Section>

      <Quiz
        question="A round includes one slow device. What decides how long the round takes?"
        options={[
          { id: 'a', label: 'The average device', feedback: 'Not quite: the server waits for the clients it needs, so the average is not what you wait for.' },
          { id: 'b', label: 'The slowest device the server waits for', correct: true, feedback: 'Yes. Unless the server drops stragglers at a deadline, the slowest participant sets the round time.' },
          { id: 'c', label: 'The fastest device', feedback: 'The fastest device finishes early and then waits.' },
        ]}
        explanation="This is why the next levels let you change the deadline and the fleet mix."
      />
    </>
  );
}
