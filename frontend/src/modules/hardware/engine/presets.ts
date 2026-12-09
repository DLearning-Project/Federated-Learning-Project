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
    id: 'lab',
    title: 'Lab cluster',
    story: 'Desktop GPUs on a fast wired network, running a small model.',
    watch: 'Nearly every client finishes every round. Keep this as your reference for the other presets.',
    config: make({ counts: { rtx: 6, agx: 2, nano: 0 } }),
  },
  {
    id: 'mixed',
    title: 'Mixed edge site',
    story: 'Four desktops, four AGX and four Nano devices training a larger CNN against a tight deadline.',
    watch: 'The slowest device class decides what happens in the round. Which class is it, and what does the server do about it?',
    config: make({ modelId: 'cnn-mobile', localEpochs: 2 }, { deadlineS: 120 }),
  },
  {
    id: 'field',
    title: 'Field site on a weak link',
    story: 'Mostly Nano devices reaching the server over a 5 Mbps connection.',
    watch: 'For the fast devices, sending the update now takes longer than training. Try fp16 or keeping 10% of the values and watch the late clients recover.',
    config: make({ counts: { rtx: 1, agx: 3, nano: 6 }, modelId: 'cnn-mobile', localEpochs: 1 }, { bandwidthCapMbps: 5, deadlineS: 150 }),
  },
  {
    id: 'battery',
    title: 'Power-capped Jetsons',
    story: 'An 8 W cap on every device keeps peak draw low, but slows training.',
    watch: 'In this model a lower cap stretches time by the same factor, so energy per round stays about the same. What you gain is a lower peak draw.',
    config: make({ counts: { rtx: 0, agx: 5, nano: 5 }, localEpochs: 3 }, { powerCapW: 8, deadlineS: 120 }),
  },
  {
    id: 'ring',
    title: 'No central server',
    story: 'Ten devices pass updates around a ring: no coordinator, no single point of failure.',
    watch: 'Switch the topology between Ring, Star and Mesh on this fleet and compare the total traffic.',
    config: make({ counts: { rtx: 2, agx: 4, nano: 4 }, topology: 'ring' }),
  },
];
