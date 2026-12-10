import { useEffect } from 'react';

import { useModuleState } from '../../../app/AppStateContext';
import type { TutorContextPayload } from '../api';

/**
 * Live experiment settings that pages publish for Ask the LoRA tutor. Only these few
 * validated settings are sent; the server recomputes every value from them.
 */
export type TutorLive = Pick<TutorContextPayload, 'compare' | 'design'>;

export function useTutorLive() {
  return useModuleState<TutorLive>('lm.tutor.live', {});
}

/** Call from a page with its current settings; updates whenever they change. */
export function usePublishTutor<K extends keyof TutorLive>(key: K, value: NonNullable<TutorLive[K]>) {
  const [, setLive] = useTutorLive();
  const json = JSON.stringify(value);
  useEffect(() => {
    setLive((prev) => ({ ...prev, [key]: JSON.parse(json) }));
  }, [key, json, setLive]);
}
