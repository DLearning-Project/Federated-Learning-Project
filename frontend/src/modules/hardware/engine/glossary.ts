/** Short, plain-language definitions used by <Term> and the Beginner glossary. */
export type TermId =
  | 'round' | 'epoch' | 'update' | 'updateSize' | 'aggregation' | 'weights' | 'deadline' | 'straggler' | 'participation' | 'offline'
  | 'memory' | 'bandwidth' | 'topology' | 'edgeAggregator' | 'mixing' | 'sparsity' | 'precision' | 'powerCap' | 'noniid' | 'ceiling' | 'projection' | 'baseline' | 'seed';

export const GLOSSARY: Record<TermId, { term: string; def: string }> = {
  round: { term: 'Round', def: 'One cycle of federated learning: the server sends the model out, devices train, and updates come back and are combined.' },
  epoch: { term: 'Local epoch', def: 'One pass over a device’s own data during its local training. More epochs mean more work per round.' },
  update: { term: 'Update', def: 'What a device sends back after training: the changes to the model’s numbers. It is not the raw data.' },
  updateSize: { term: 'Update size', def: 'How many bytes one update takes to send. It depends on the model, the number format and how many values are kept.' },
  aggregation: { term: 'Aggregation', def: 'Combining the devices’ updates into one new global model, usually by averaging.' },
  weights: { term: 'FedAvg weights (nₖ / N)', def: 'In FedAvg each device counts in proportion to its share of the data: nₖ samples out of N in total. A device with twice the data gets twice the say.' },
  deadline: { term: 'Deadline', def: 'The longest the server waits for a device in one round. Devices that are not done by then are left out of that round.' },
  straggler: { term: 'Straggler', def: 'A device that is much slower than the others. If the server waits for it, it slows the whole round; if the server does not, its update is lost.' },
  participation: { term: 'Participation', def: 'The share of devices whose update made it into a round. Low participation means less of the data is learned from.' },
  offline: { term: 'Offline', def: 'The device was not reachable this round, for example because of a flat battery or a lost connection.' },
  memory: { term: 'Out of memory', def: 'The device does not have enough memory to hold the model while training, so it cannot take part at all.' },
  bandwidth: { term: 'Bandwidth', def: 'How fast a device can send and receive data. A slow link makes sending the update the longest part of the round.' },
  topology: { term: 'Topology', def: 'Who exchanges updates with whom: through one server (star), through edge helpers (tree), or directly between devices (ring, mesh).' },
  edgeAggregator: { term: 'Edge aggregator', def: 'A nearby device (here an RTX Desktop) that merges its neighbours’ updates and forwards a single combined update to the server.' },
  mixing: { term: 'Mixing matrix', def: 'In decentralized learning, a table of weights: row i shows how much device i takes from each device (and itself) when it averages. Each row adds up to 1.' },
  sparsity: { term: 'Values kept', def: 'Sending only the largest changes in an update and dropping the rest. It saves bytes but loses a little information.' },
  precision: { term: 'Precision', def: 'How many bytes each number takes: fp32 uses 4, fp16 uses 2, int8 uses 1. Fewer bytes means a smaller update and slightly less exact numbers.' },
  powerCap: { term: 'Power cap', def: 'A limit on how much power a device may draw. A lower cap slows training, so rounds take longer.' },
  noniid: { term: 'Non-IID data (α)', def: 'When devices hold different kinds of data. A low α means each device sees only a few classes; a high α means everyone sees an even mix.' },
  ceiling: { term: 'Accuracy ceiling', def: 'The best accuracy the simulated model can reach with this data. Skewed data lowers it.' },
  projection: { term: 'Projected accuracy', def: 'A simulated estimate of accuracy after many rounds, using how much of the data took part per round. It is not a real training result.' },
  baseline: { term: 'Baseline', def: 'The setup you compare against. Change one thing at a time and see whether the result got better or worse.' },
  seed: { term: 'Dropout re-roll', def: 'Which devices go offline or run slow is drawn at random but fixed, so the same setup gives the same result. Re-roll to see a different draw.' },
};
