import { CLASSES, DEVICES, LIMIT_PER_CLASS, MAX_TOTAL, type DeviceClass } from '../engine/devices';
import { totalClients } from '../engine/simulate';

/** Device counts per class, with + / − steppers. Limits: 8 per class, 24 in total. */
export function FleetBuilder({ counts, onChange }: { counts: Record<DeviceClass, number>; onChange: (next: Record<DeviceClass, number>) => void }) {
  const total = totalClients(counts);
  const step = (cls: DeviceClass, d: number) => onChange({ ...counts, [cls]: counts[cls] + d });
  return (
    <div className="dt-fleet" role="group" aria-label="Fleet: number of devices per class">
      {CLASSES.map((cls) => {
        const d = DEVICES[cls];
        return (
          <div key={cls} className="dt-fleet-row">
            <span className="dt-dot" style={{ background: d.fill }} aria-hidden>
              {d.letter}
            </span>
            <span className="dt-fleet-name">
              <strong>{d.label}</strong>
              <span className="small muted">{d.role}</span>
            </span>
            <button type="button" className="btn btn-secondary dt-step" aria-label={`Remove one ${d.label}`} disabled={counts[cls] <= 0} onClick={() => step(cls, -1)}>
              −
            </button>
            <output className="dt-count" aria-label={`${d.label} count`}>
              {counts[cls]}
            </output>
            <button type="button" className="btn btn-secondary dt-step" aria-label={`Add one ${d.label}`} disabled={counts[cls] >= LIMIT_PER_CLASS || total >= MAX_TOTAL} onClick={() => step(cls, 1)}>
              +
            </button>
          </div>
        );
      })}
      <p className="small muted">
        {total} devices · at most {LIMIT_PER_CLASS} of each class and {MAX_TOTAL} in total
      </p>
    </div>
  );
}
