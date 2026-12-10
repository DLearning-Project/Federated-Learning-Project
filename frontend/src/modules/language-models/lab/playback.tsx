import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from 'react';

/*
 * Playback for the Beginner page's animations (language-models module only).
 *
 * A PlaybackGroup lets only one animation play at a time:
 *  - Autoplay starts once per animation, when most of it is visible, and only if nothing
 *    else in the group is playing. A deferred autoplay is retried when the playing
 *    animation finishes or is paused, and only fires if the deferred one is still visible.
 *  - When several animations become visible together, the one earlier on the page
 *    (lower `priority`) autoplays first. The group owns a single IntersectionObserver so
 *    it sees those visibility changes in one batch and decides deterministically.
 *  - An explicit Play / Resume / Replay pauses whatever else is playing; the paused
 *    animation keeps its position.
 *  - Inspecting a phase (e.g. selecting a Round code block) pauses an animation but keeps
 *    its hold on the group, so a waiting animation does not autoplay while the learner
 *    looks. The hold ends when that animation plays again or another is started explicitly.
 */

interface Member {
  priority: number;
  pause: () => void;
  /** False once autoplay has been used or the learner took over, or with reduced motion. */
  canAutoplay: () => boolean;
  startAutoplay: () => void;
  visible: boolean;
  el?: Element;
}

const VISIBLE_RATIO = 0.6;

function createPlaybackGroup() {
  let active: string | null = null;
  let observer: IntersectionObserver | null = null;
  const members = new Map<string, Member>();
  const byElement = new Map<Element, string>();

  /** Start the highest-priority visible animation still waiting to autoplay, if none is playing. */
  const arbitrate = () => {
    if (active) return;
    const next = [...members.entries()]
      .filter(([, m]) => m.visible && m.canAutoplay())
      .sort(([, a], [, b]) => a.priority - b.priority)[0];
    next?.[1].startAutoplay();
  };

  const getObserver = () => {
    if (!observer && typeof IntersectionObserver !== 'undefined') {
      observer = new IntersectionObserver(
        (entries) => {
          for (const e of entries) {
            const m = members.get(byElement.get(e.target) ?? '');
            if (m) m.visible = e.isIntersecting && e.intersectionRatio >= VISIBLE_RATIO;
          }
          arbitrate();
        },
        { threshold: [0, VISIBLE_RATIO] },
      );
    }
    return observer;
  };

  return {
    register(id: string, member: Omit<Member, 'visible' | 'el'>, el: Element | null) {
      const m: Member = { ...member, visible: false, el: el ?? undefined };
      members.set(id, m);
      if (el) {
        byElement.set(el, id);
        const obs = getObserver();
        if (obs) obs.observe(el);
        else m.visible = true; // no IntersectionObserver: treat as visible
      }
      arbitrate();
      return () => {
        if (m.el) {
          observer?.unobserve(m.el);
          byElement.delete(m.el);
        }
        members.delete(id);
        if (active === id) {
          active = null;
          arbitrate();
        }
      };
    },
    claim(id: string) {
      if (active && active !== id) members.get(active)?.pause();
      active = id;
    },
    release(id: string) {
      if (active !== id) return;
      active = null;
      arbitrate();
    },
    /** Keep `id` as the group's active animation while it is paused for inspection. */
    hold(id: string) {
      if (!active) active = id;
    },
    arbitrate,
  };
}

type PlaybackGroup = ReturnType<typeof createPlaybackGroup>;

const PlaybackContext = createContext<PlaybackGroup | null>(null);

export function PlaybackProvider({ children }: { children: ReactNode }) {
  const [group] = useState(createPlaybackGroup);
  return <PlaybackContext.Provider value={group}>{children}</PlaybackContext.Provider>;
}

export function usePrefersReducedMotion() {
  const query = '(prefers-reduced-motion: reduce)';
  const [reduced, setReduced] = useState(() => typeof window !== 'undefined' && !!window.matchMedia?.(query).matches);
  useEffect(() => {
    const mql = window.matchMedia?.(query);
    if (!mql) return;
    const onChange = () => setReduced(mql.matches);
    mql.addEventListener('change', onChange);
    return () => mql.removeEventListener('change', onChange);
  }, []);
  return reduced;
}

export type Speed = 1 | 3;
const SPEEDS = [1, 3] as const;

export interface Timeline {
  reduced: boolean;
  /** Position in 1× milliseconds. */
  elapsed: number;
  playing: boolean;
  done: boolean;
  speed: Speed;
  speeds: readonly Speed[];
  nextSpeed: Speed;
  /** Attach to the element whose visibility triggers autoplay. */
  targetRef: React.RefObject<HTMLDivElement>;
  play: () => void;
  pause: () => void;
  replay: () => void;
  seek: (ms: number) => void;
  /** Pause and show the position `ms` without letting another animation autoplay. */
  inspect: (ms: number) => void;
  toggleSpeed: () => void;
}

/**
 * A pausable variable-speed clock for one animation. `elapsed` is measured in 1× time, so a speed
 * change applies from the current position and everything derived from `elapsed` stays in
 * step. Frames are capped so a background tab does not skip ahead.
 * `priority` orders autoplay when several animations in a PlaybackProvider become visible
 * together (lower first); outside a provider the animation coordinates only with itself.
 */
export function useTimeline(id: string, total: number, priority = 0): Timeline {
  const reduced = usePrefersReducedMotion();
  const shared = useContext(PlaybackContext);
  const [own] = useState(createPlaybackGroup);
  const group = shared ?? own;
  const [elapsed, setElapsed] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<Speed>(1);
  const elapsedRef = useRef(0);
  const speedRef = useRef<Speed>(1);
  const autoUsedRef = useRef(false);
  const holdingRef = useRef(false);
  const reducedRef = useRef(reduced);
  reducedRef.current = reduced;
  const targetRef = useRef<HTMLDivElement>(null);

  const begin = useCallback(() => {
    holdingRef.current = false;
    group.claim(id); // synchronous, so two animations can never both start
    setPlaying(true);
  }, [group, id]);

  useEffect(
    () =>
      group.register(
        id,
        {
          priority,
          pause: () => setPlaying(false),
          canAutoplay: () => !reducedRef.current && !autoUsedRef.current && elapsedRef.current < total,
          startAutoplay: () => {
            autoUsedRef.current = true;
            begin();
          },
        },
        targetRef.current,
      ),
    [group, id, priority, total, begin],
  );

  useEffect(() => {
    if (!playing && !holdingRef.current) group.release(id);
  }, [playing, group, id]);

  useEffect(() => {
    if (reduced) setPlaying(false);
    else group.arbitrate();
  }, [reduced, group]);

  useEffect(() => {
    if (!playing || reduced) return;
    let last = performance.now();
    let frame = requestAnimationFrame(function tick(now) {
      elapsedRef.current = Math.min(total, elapsedRef.current + Math.min(now - last, 100) * speedRef.current);
      last = now;
      setElapsed(elapsedRef.current);
      if (elapsedRef.current >= total) {
        setPlaying(false);
        return;
      }
      frame = requestAnimationFrame(tick);
    });
    return () => cancelAnimationFrame(frame);
  }, [playing, reduced, total]);

  const nextSpeed = speed === 1 ? 3 : 1;

  const seek = useCallback(
    (ms: number) => {
      autoUsedRef.current = true; // the learner has taken over; no autoplay later
      elapsedRef.current = Math.min(total, Math.max(0, ms));
      setElapsed(elapsedRef.current);
    },
    [total],
  );

  return {
    reduced,
    elapsed,
    playing,
    done: elapsed >= total,
    speed,
    speeds: SPEEDS,
    nextSpeed,
    targetRef,
    play: () => {
      autoUsedRef.current = true;
      if (elapsedRef.current < total) begin();
    },
    pause: () => setPlaying(false),
    replay: () => {
      autoUsedRef.current = true;
      elapsedRef.current = 0;
      setElapsed(0);
      begin();
    },
    seek,
    inspect: (ms: number) => {
      holdingRef.current = true;
      group.hold(id);
      setPlaying(false);
      seek(ms);
    },
    toggleSpeed: () => {
      speedRef.current = nextSpeed;
      setSpeed(nextSpeed);
    },
  };
}

/** Phase index and eased motion progress (0–1) at a position on a phase timeline. */
export function phaseAt(elapsed: number, starts: number[], motionDelay: number, motionMs: number) {
  let i = starts.length - 1;
  while (i > 0 && elapsed < starts[i]) i--;
  const t = Math.min(1, Math.max(0, (elapsed - starts[i] - motionDelay) / motionMs));
  const u = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  return { index: i, u };
}

/**
 * Controls under an animation: Play/Pause/Resume, Replay and a speed selector; with reduced
 * motion, Previous / Next instead.
 */
export function PlaybackControls({ t, index, count, onStep }: { t: Timeline; index: number; count: number; onStep: (i: number) => void }) {
  if (t.reduced) {
    return (
      <div className="btn-row lm-round-controls">
        <button type="button" className="btn btn-secondary" disabled={index === 0} onClick={() => onStep(index - 1)}>
          Previous step
        </button>
        <button type="button" className="btn btn-secondary" disabled={index === count - 1} onClick={() => onStep(index + 1)}>
          Next step
        </button>
      </div>
    );
  }
  const notStarted = !t.playing && t.elapsed === 0;
  return (
    <div className="btn-row lm-round-controls">
      <button type="button" className="btn btn-secondary" disabled={t.done && !t.playing} onClick={t.playing ? t.pause : t.play}>
        {t.playing || t.done ? 'Pause' : notStarted ? 'Play' : 'Resume'}
      </button>
      <button type="button" className="btn btn-secondary" onClick={t.replay}>
        Replay
      </button>
      <button type="button" className="btn btn-secondary lm-round-speed" onClick={t.toggleSpeed} title="Playback speed">
        <span className="visually-hidden">
          Playback speed: {t.speed}×. Switch to {t.nextSpeed}×.
        </span>
        {t.speeds.map((speed) => (
          <span key={speed} aria-hidden className={t.speed === speed ? 'on' : undefined}>
            {speed}×
          </span>
        ))}
      </button>
    </div>
  );
}
