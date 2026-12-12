import type { TwinConfig } from './simulate';

export const BASE_CONFIG: TwinConfig = {
  counts: { rtx: 4, agx: 4, nano: 4 },
  topology: 'star',
  modelId: 'cnn-small',
  precision: 'fp32',
  keep: 1,
  localEpochs: 3,
  rounds: 8,
  limits: { bandwidthCapMbps: null, memoryCapGb: null, powerCapW: null, deadlineS: 150 },
  dataset: 'svhn',
  alpha: 100,
  targetAcc: 85,
  seed: 20261014,
};

export interface Preset {
  id: string;
  title: string;
  story: string;
  /** What to look for: shown before the learner runs the scenario. */
  watch: string;
  config: TwinConfig;
}

const make = (over: Partial<TwinConfig>, limits: Partial<TwinConfig['limits']> = {}): TwinConfig => ({
  ...BASE_CONFIG,
  ...over,
  limits: { ...BASE_CONFIG.limits, ...limits },
});

export const PRESETS: Preset[] = [
  {
    id: 'starter',
    title: 'Starter fleet',
    story: 'Four desktops, four AGX and four Nano devices training a small CNN on evenly mixed data.',
    watch: 'Almost every device finishes every round. Keep this as your reference, then try the other scenarios and see what goes wrong.',
    config: BASE_CONFIG,
  },
  {
    id: 'mixed',
    title: 'Mixed edge site',
    story: 'The same fleet, but a larger CNN and a tight deadline.',
    watch: 'The slowest device class decides what happens in the round. Which class is it, and what does the server do about it?',
    config: make({ modelId: 'cnn-mobile', localEpochs: 2 }, { deadlineS: 80 }),
  },
  {
    id: 'field',
    title: 'Field site on a weak link',
    story: 'Mostly Nano devices reaching the server over a 5 Mbps connection.',
    watch: 'For the fast devices, sending the update now takes longer than training. Try fp16 or keeping 10% of the values and watch the late devices recover. What does it cost in accuracy progress?',
    config: make({ counts: { rtx: 1, agx: 3, nano: 6 }, modelId: 'cnn-mobile', localEpochs: 1 }, { bandwidthCapMbps: 5, deadlineS: 110 }),
  },
  {
    id: 'battery',
    title: 'Power-capped Jetsons',
    story: 'An 8 W cap on every device keeps peak draw low, but slows training.',
    watch: 'In this model a lower cap stretches time by the same factor, so energy per round stays about the same. What you gain is a lower peak draw.',
    config: make({ counts: { rtx: 0, agx: 5, nano: 5 }, localEpochs: 3 }, { powerCapW: 8, deadlineS: 200 }),
  },
  {
    id: 'ring',
    title: 'No central server',
    story: 'Ten devices pass updates around a ring: no coordinator, no single point of failure.',
    watch: 'Switch the topology between Ring, Star and Mesh on this fleet and compare the traffic. Then open the exchange matrix to see who talks to whom.',
    config: make({ counts: { rtx: 2, agx: 4, nano: 4 }, topology: 'ring' }),
  },
  {
    id: 'skewed',
    title: 'Skewed data',
    story: 'The starter fleet again, but each device holds only a few classes (α = 0.1).',
    watch: 'Cost per round is unchanged. Look at the projected accuracy and the time to reach the target: what did the skew cost?',
    config: make({ alpha: 0.1 }),
  },
];

/** Everything that defines a scenario except the random seed, so re-rolling dropouts keeps the same preset. */
export const setupKey = (c: TwinConfig): string => JSON.stringify({ ...c, seed: 0 });
export const matchingPreset = (c: TwinConfig): Preset | undefined => PRESETS.find((p) => setupKey(p.config) === setupKey(c));
