import { createContext, useContext, useEffect, useId, useRef, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { CloseIcon } from '../../../components/Icons';
import { LoadingState } from '../../../components/StatusMessage';

/**
 * Developer View (spec §11): a right-side drawer with Code, Math, Data and Pipeline
 * tabs, opened from a "</> Developer" button on each card. It is not a learning
 * level: it is available at every level. The drawer is rendered by the button
 * itself, so its content always reflects the card's current settings.
 *
 * Code is the real repository source, loaded on demand (Vite ?raw imports) and
 * cut to the named function or class. Nothing here is pseudocode unless a
 * snippet says so.
 */

const REPO = 'https://github.com/DLearning-Project/Federated-Learning-Project/blob/main/';

/** Repository files the drawer may show, loaded only when a drawer opens. */
const SOURCES: Record<string, () => Promise<{ default: string }>> = {
  'backend/app/modules/acoustics/dsp.py': () => import('../../../../../backend/app/modules/acoustics/dsp.py?raw'),
  'backend/app/modules/acoustics/service.py': () => import('../../../../../backend/app/modules/acoustics/service.py?raw'),
  'backend/app/modules/acoustics/schemas.py': () => import('../../../../../backend/app/modules/acoustics/schemas.py?raw'),
  'training/acoustics/fedavg.py': () => import('../../../../../training/acoustics/fedavg.py?raw'),
  'training/acoustics/train.py': () => import('../../../../../training/acoustics/train.py?raw'),
  'training/acoustics/model.py': () => import('../../../../../training/acoustics/model.py?raw'),
  'training/acoustics/export_web.py': () => import('../../../../../training/acoustics/export_web.py?raw'),
  'frontend/src/modules/acoustics/presets.ts': () => import('../presets.ts?raw'),
};

export type SourcePath = keyof typeof SOURCES;

export interface CodeRef {
  /** What this snippet does, in a few words. */
  label: string;
  path: SourcePath;
  /** Python: a top-level def / class / NAME = ...; TypeScript: an exported const or function. */
  symbol: string;
}

export interface DevContent {
  title: string;
  code?: CodeRef[];
  math?: ReactNode;
  /** Shown as formatted JSON (the actual request/response or the data behind the chart). */
  data?: unknown;
  dataNote?: ReactNode;
  pipeline?: string[];
}

type Tab = 'code' | 'math' | 'data' | 'pipeline';
const TAB_LABELS: Record<Tab, string> = { code: 'Code', math: 'Math', data: 'Data', pipeline: 'Pipeline' };

interface DevState {
  openId: string | null;
  setOpenId: (id: string | null) => void;
  tab: Tab;
  setTab: (t: Tab) => void;
}

const DevContext = createContext<DevState | null>(null);

export function DeveloperViewProvider({ children }: { children: ReactNode }) {
  const [openId, setOpenId] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>('code');
  return <DevContext.Provider value={{ openId, setOpenId, tab, setTab }}>{children}</DevContext.Provider>;
}

/** Cut one top-level Python definition (with its decorators) or one TS export out of a file. */
export function extractSymbol(src: string, symbol: string): { text: string; start: number; end: number } {
  const lines = src.replace(/\r\n/g, '\n').split('\n');
  const esc = symbol.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const head = new RegExp(`^(?:async def|def|class|export (?:const|function|interface|type)|const|function)\\s+${esc}\\b|^${esc}\\s*[:=]`);
  let i = lines.findIndex((l) => head.test(l));
  if (i < 0) return { text: src, start: 1, end: lines.length };
  while (i > 0 && lines[i - 1].startsWith('@')) i--;
  let j = i + 1;
  const ts = lines[i].startsWith('export') || lines[i].startsWith('const') || lines[i].startsWith('function');
  for (; j < lines.length; j++) {
    const l = lines[j];
    if (ts) {
      if (/^[}\]]/.test(l)) {
        j++;
        break;
      }
      continue;
    }
    if (l.length > 0 && !/^[\s)#\]}]/.test(l)) break;
  }
  while (j > i + 1 && lines[j - 1].trim() === '') j--;
  return { text: lines.slice(i, j).join('\n'), start: i + 1, end: j };
}

const PY_KW = /\b(def|class|return|for|in|if|elif|else|import|from|as|with|while|raise|try|except|not|and|or|is|None|True|False|lambda|yield|const|let|export|function|interface|type)\b/g;

/** Tiny highlighter: comments, strings and keywords. Escapes HTML first. */
function highlight(code: string): string {
  const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  return code
    .split('\n')
    .map((line) => {
      const m = line.match(/^(.*?)(\s#.*|^#.*|\s\/\/.*)$/);
      const body = m ? m[1] : line;
      const comment = m ? m[2] : '';
      const parts = body.split(/("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')/g);
      const html = parts
        .map((p, k) => (k % 2 === 1 ? `<span class="st">${esc(p)}</span>` : esc(p).replace(PY_KW, '<span class="kw">$1</span>')))
        .join('');
      return html + (comment ? `<span class="cm">${esc(comment)}</span>` : '');
    })
    .join('\n');
}

function CodeBlock({ refItem }: { refItem: CodeRef }) {
  const [state, setState] = useState<{ text: string; start: number; end: number } | null>(null);
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    let alive = true;
    void SOURCES[refItem.path]().then((m) => alive && setState(extractSymbol(m.default, refItem.symbol)));
    return () => {
      alive = false;
    };
  }, [refItem.path, refItem.symbol]);
  const lang = refItem.path.endsWith('.py') ? 'Python' : 'TypeScript';
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-2)' }}>
      <div className="ac-code-head">
        <span>
          <strong>{refItem.label}</strong>
          <span className="muted">
            {' '}
            · {lang} · <code>{refItem.path}</code>
            {state && ` lines ${state.start}–${state.end}`}
          </span>
        </span>
        <span className="btn-row" style={{ gap: 'var(--space-2)' }}>
          <button
            type="button"
            className="btn btn-ghost"
            disabled={!state}
            onClick={() => {
              if (!state) return;
              void navigator.clipboard?.writeText(state.text).then(() => {
                setCopied(true);
                window.setTimeout(() => setCopied(false), 1500);
              });
            }}
          >
            {copied ? 'Copied' : 'Copy code'}
          </button>
          <a className="btn btn-ghost" href={`${REPO}${refItem.path}${state ? `#L${state.start}-L${state.end}` : ''}`} target="_blank" rel="noreferrer">
            View on GitHub
          </a>
        </span>
      </div>
      {state ? (
        <pre className="ac-code" tabIndex={0} aria-label={`${refItem.label} source code`}>
          <code dangerouslySetInnerHTML={{ __html: highlight(state.text) }} />
        </pre>
      ) : (
        <LoadingState label="Loading source…" />
      )}
    </div>
  );
}

function Drawer({ content, onClose }: { content: DevContent; onClose: () => void }) {
  const ctx = useContext(DevContext)!;
  const closeRef = useRef<HTMLButtonElement>(null);
  const titleId = useId();
  const tabs = (['code', 'math', 'data', 'pipeline'] as Tab[]).filter((t) =>
    t === 'code' ? content.code?.length : t === 'math' ? content.math : t === 'data' ? content.data !== undefined : content.pipeline?.length,
  );
  const tab = tabs.includes(ctx.tab) ? ctx.tab : tabs[0];

  useEffect(() => {
    closeRef.current?.focus();
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose();
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);

  return createPortal(
    <aside role="dialog" aria-modal="false" aria-labelledby={titleId} className="ac-drawer">
      <div className="ac-drawer-head">
        <div>
          <span className="eyebrow">Developer view</span>
          <h2 id={titleId} style={{ fontSize: 'var(--text-card-heading)' }}>
            {content.title}
          </h2>
        </div>
        <button ref={closeRef} type="button" className="btn btn-secondary" aria-label="Close developer view" onClick={onClose}>
          <CloseIcon />
        </button>
      </div>
      <div className="segmented" role="tablist" aria-label="Developer view sections">
        {tabs.map((t) => (
          <button key={t} type="button" role="tab" aria-selected={tab === t} onClick={() => ctx.setTab(t)}>
            {TAB_LABELS[t]}
          </button>
        ))}
      </div>
      <div role="tabpanel" style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-4)' }}>
        {tab === 'code' && content.code?.map((c) => <CodeBlock key={`${c.path}:${c.symbol}`} refItem={c} />)}
        {tab === 'math' && <div className="prose small">{content.math}</div>}
        {tab === 'data' && (
          <>
            {content.dataNote && <div className="small">{content.dataNote}</div>}
            <pre className="ac-code ac-json" tabIndex={0} aria-label="Data as JSON">
              {JSON.stringify(content.data, (_k, v) => (typeof v === 'number' && !Number.isInteger(v) ? Number(v.toPrecision(6)) : v), 2)}
            </pre>
            <div>
              <button type="button" className="btn btn-ghost" onClick={() => void navigator.clipboard?.writeText(JSON.stringify(content.data, null, 2))}>
                Copy JSON
              </button>
            </div>
          </>
        )}
        {tab === 'pipeline' && (
          <ol className="ac-pipeline" aria-label="How this visualization is produced">
            {content.pipeline?.map((p) => <li key={p}>{p}</li>)}
          </ol>
        )}
      </div>
    </aside>,
    document.body,
  );
}

/** The "</> Developer" button for a card's header. */
export function DevButton({ content }: { content: DevContent }) {
  const ctx = useContext(DevContext);
  const id = useId();
  if (!ctx) return null;
  const open = ctx.openId === id;
  return (
    <>
      <button
        type="button"
        className="btn btn-secondary ac-btn-dev"
        aria-expanded={open}
        aria-label={`Developer view: ${content.title}`}
        onClick={() => ctx.setOpenId(open ? null : id)}
      >
        {'</>'} Developer
      </button>
      {open && <Drawer content={content} onClose={() => ctx.setOpenId(null)} />}
    </>
  );
}
