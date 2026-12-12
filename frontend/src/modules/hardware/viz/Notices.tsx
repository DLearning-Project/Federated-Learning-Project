import { StatusMessage } from '../../../components/StatusMessage';
import type { Notice } from '../engine/simulate';

/** Plain-language warnings about the current setup (empty fleet, Tree without desktops, heavy mesh traffic, and so on). */
export function Notices({ notices }: { notices: Notice[] }) {
  if (!notices.length) return null;
  return (
    <div className="dt-notices">
      {notices.map((n) => (
        <StatusMessage key={n.id} tone={n.tone} title={n.title}>
          {n.text}
        </StatusMessage>
      ))}
    </div>
  );
}
