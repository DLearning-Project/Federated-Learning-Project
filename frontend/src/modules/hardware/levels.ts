import { useModuleState } from '../../app/AppStateContext';

/**
 * The only file in this module that decides where the learning level comes from.
 *
 *  - If the site has a shared level system (`src/app/learning.tsx` from the unified shell), the module
 *    uses it, so one choice applies to every page, and its own level switcher stays hidden.
 *  - Otherwise the module keeps its own level (stored under the same localStorage key the shared
 *    system uses, so the two interoperate) and shows a level switcher inside the page.
 *
 * The check happens once at build time, so the module works with or without the unified changes and
 * needs no edits when they are merged.
 */
export type DtLevel = 'beginner' | 'intermediate' | 'advanced';

export const LEVELS: { id: DtLevel; label: string; bloom: string; doing: string }[] = [
  { id: 'beginner', label: 'Beginner', bloom: 'Remember & Understand', doing: 'Learn the vocabulary and the big picture with guided, read-and-look explanations.' },
  { id: 'intermediate', label: 'Intermediate', bloom: 'Apply & Analyze', doing: 'Play with preconfigured tools and see how each change moves the results.' },
  { id: 'advanced', label: 'Advanced', bloom: 'Evaluate & Create', doing: 'Build your own variation, then use the evidence to defend your choices. Open the Developer view to see the code.' },
];

const STORE = 'fl-explorer.level';

function readSaved(): DtLevel {
  try {
    const v = window.localStorage.getItem(STORE);
    if (v === 'intermediate' || v === 'advanced') return v;
  } catch {
    /* storage blocked: use the default */
  }
  return 'beginner';
}

function useLocalLevel(): [DtLevel, (l: DtLevel) => void] {
  const [level, setLevel] = useModuleState<DtLevel>('dt.level', readSaved());
  return [
    level,
    (l) => {
      try {
        window.localStorage.setItem(STORE, l);
      } catch {
        /* the in-memory value still works */
      }
      setLevel(l);
    },
  ];
}

type SharedLevelHook = () => [DtLevel, (l: DtLevel) => void];
const shared = import.meta.glob('../../app/learning.tsx', { eager: true }) as Record<string, { useAppLevel?: SharedLevelHook }>;
const sharedHook = Object.values(shared)[0]?.useAppLevel;

/** True when a site-wide level bar exists, so this module should not show its own. */
export const HAS_SHARED_LEVEL = Boolean(sharedHook);

/** The learner's level. The source is fixed at build time, so this is a stable hook. */
export const useLevel: SharedLevelHook = sharedHook ?? useLocalLevel;
