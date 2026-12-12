/**
 * Short lessons and self-check questions, adapted from the FL-DigiTwin dashboard (tutorContent.js).
 * `analogy` and `plain` are for Beginner; `formal` is the technical form for later levels.
 */
export interface Concept {
  id: 'centralized' | 'decentralized' | 'tree' | 'alpha';
  title: string;
  analogy: string;
  plain: string;
  formal: string;
  points: string[];
}

export const CONCEPTS: Concept[] = [
  {
    id: 'centralized',
    title: 'Centralized: one server coordinates (Star)',
    analogy: 'Like a teacher who collects every student’s homework, merges it into one master answer key, then hands the updated key back to the class.',
    plain: 'A central server sends out the model, collects every device’s update and merges them into the next model. This is the classic FedAvg pattern.',
    formal: 'FedAvg: w(t+1) = Σₖ (nₖ / n) · wₖ, with nₖ the sample count of client k and n = Σₖ nₖ. Per round the server handles 2N model transfers, so its bandwidth and merge time grow linearly with N.',
    points: ['One place to merge, monitor and audit.', 'One bottleneck: the server’s bandwidth and uptime limit everyone.'],
  },
  {
    id: 'decentralized',
    title: 'Decentralized: devices talk to each other (Ring, Mesh)',
    analogy: 'Like neighbours passing a rumour: everyone talks only to the people next to them, yet the news still reaches the whole street.',
    plain: 'There is no central authority. Each device averages the updates it receives from its neighbours until the group agrees.',
    formal: 'Gossip step: wᵢ ← Σⱼ Wᵢⱼ · wⱼ with a doubly-stochastic mixing matrix W. A ring needs about N/2 hops to mix; a full mesh mixes in one hop but needs N(N−1)/2 links.',
    points: ['Losing one device, or the monitoring server, does not stop training.', 'More hops and links as the group grows, so sync takes longer.'],
  },
  {
    id: 'tree',
    title: 'Tree: a middle path (client, edge, cloud)',
    analogy: 'Like team leads: each lead merges their own team’s reports and sends the director one summary instead of twenty.',
    plain: 'RTX Desktops act as edge aggregators. Jetsons send their updates to a desktop, which forwards one merged update to the server.',
    formal: 'Two-level aggregation: edge e computes wₑ = Σₖ∈ₑ nₖ wₖ / nₑ, then the server merges edges weighted by nₑ. The result equals global FedAvg, but server fan-in drops from N to the number of edges, at the cost of one extra hop.',
    points: ['Much less traffic into the server.', 'Needs at least one RTX Desktop to act as an aggregator.'],
  },
  {
    id: 'alpha',
    title: 'Non-IID data: when devices see different things (α)',
    analogy: 'Like dealing a deck of cards: with a high α everyone gets a fair mix of suits; with a low α one player ends up holding almost all the hearts.',
    plain: 'Each device’s class mix is drawn at random. A low α makes devices very different from one another, which slows learning and lowers the best accuracy you can reach.',
    formal: 'Client class proportions pₖ ~ Dirichlet(α·1_C). As α → 0 each pₖ collapses onto one class; as α → ∞ it approaches the uniform 1/C.',
    points: ['α = 0.1 is extreme, α = 1 is mild, α = 100 is practically even.'],
  },
];

export interface Check {
  q: string;
  options: string[];
  answer: number;
  why: string;
}

export const CHECKS: Check[] = [
  { q: 'A round includes one slow device and the server waits for everyone. What decides how long the round takes?', options: ['The average device', 'The slowest device the server waits for', 'The fastest device'], answer: 1, why: 'Unless the server drops stragglers at a deadline, the slowest participant sets the round time.' },
  { q: 'What is the main risk of a centralized (star) topology?', options: ['Devices cannot train locally', 'The server is a single point of bottleneck and failure', 'Updates are never combined', 'Every device needs a GPU'], answer: 1, why: 'Every update flows through the server, so its bandwidth and uptime limit the whole system.' },
  { q: 'In decentralized gossip learning, sync time tends to…', options: ['Stay constant whatever the fleet size', 'Disappear completely', 'Grow with the number of hops and peers', 'Depend only on the dataset'], answer: 2, why: 'Agreement needs several exchange hops, so more peers mean more waiting.' },
  { q: 'If the central server goes offline, which setup keeps training?', options: ['Star', 'Tree', 'Neither', 'Ring or mesh'], answer: 3, why: 'Peers merge updates themselves; the server only monitors in ring and mesh modes.' },
  { q: 'What does a LOWER α mean?', options: ['Evenly mixed data on every device', 'Higher label imbalance between devices', 'Fewer devices', 'A smaller dataset'], answer: 1, why: 'A low α concentrates each device on a few classes.' },
];
