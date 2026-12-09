/**
 * Device classes and topologies of the digital twin.
 * Numbers are illustrative and taken from the FL-DigiTwin dashboard (fleet.js: DEVICE_TYPES,
 * POWER_BUDGET, SERVER_HW), not measurements of real hardware.
 */
export type DeviceClass = 'rtx' | 'agx' | 'nano';
export const CLASSES: DeviceClass[] = ['rtx', 'agx', 'nano'];

export interface DeviceSpec {
  id: DeviceClass;
  label: string;
  letter: string;
  role: string;
  /** Average power while training (W): midpoint of the dashboard's range. */
  trainPowerW: number;
  /** Radio power while sending or receiving (W). */
  radioPowerW: number;
  /** Reference power budget (W). */
  powerBudgetW: number;
  /** Time per local epoch relative to the RTX Desktop (RTX = 1). */
  slowdown: number;
  /** Memory available for training (GB). */
  memGb: number;
  /** Usable uplink speed (Mbps). */
  linkMbps: number;
  /** Chance per round that the device is offline. */
  offlineP: number;
  fill: string;
}

export const DEVICES: Record<DeviceClass, DeviceSpec> = {
  rtx: { id: 'rtx', label: 'RTX Desktop', letter: 'R', role: 'Desktop GPU node, can act as an edge aggregator', trainPowerW: 175, radioPowerW: 4, powerBudgetW: 250, slowdown: 1, memGb: 12, linkMbps: 940, offlineP: 0.01, fill: 'var(--color-ink)' },
  agx: { id: 'agx', label: 'Jetson AGX Orin', letter: 'A', role: 'Edge AI module, high performance', trainPowerW: 37.5, radioPowerW: 2.5, powerBudgetW: 60, slowdown: 2.5, memGb: 32, linkMbps: 940, offlineP: 0.03, fill: 'var(--color-orange)' },
  nano: { id: 'nano', label: 'Jetson Orin Nano', letter: 'N', role: 'Edge AI module, compact', trainPowerW: 11, radioPowerW: 1.5, powerBudgetW: 15, slowdown: 9, memGb: 8, linkMbps: 300, offlineP: 0.06, fill: 'var(--color-yellow)' },
};

/** Central server (Jetson AGX Orin in the dashboard): fixed + per-client aggregation time. */
export const SERVER = { baseMs: 20, perClientMs: 4 };

export type TopologyId = 'star' | 'hierarchical' | 'ring' | 'mesh';
export const TOPOLOGY_IDS: TopologyId[] = ['star', 'hierarchical', 'ring', 'mesh'];

export const TOPOLOGIES: Record<TopologyId, { label: string; kind: 'centralized' | 'decentralized'; blurb: string }> = {
  star: { label: 'Star (centralized FedAvg)', kind: 'centralized', blurb: 'Every device exchanges model updates directly with the central server. Devices never talk to each other.' },
  hierarchical: { label: 'Tree (client-edge-cloud)', kind: 'centralized', blurb: 'RTX Desktops act as edge aggregators: Jetsons send to a desktop, which forwards one merged update to the server.' },
  ring: { label: 'Ring (decentralized)', kind: 'decentralized', blurb: 'Devices pass updates to their neighbours around a ring. No central aggregator.' },
  mesh: { label: 'Full mesh (decentralized gossip)', kind: 'decentralized', blurb: 'Every device exchanges updates with every other device. Most resilient, most traffic.' },
};

export const LIMIT_PER_CLASS = 8;
export const MAX_TOTAL = 24;
