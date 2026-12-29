/**
 * Pure TypeScript Multi-Layer Perceptron (MLP) & Backpropagation Engine.
 * Resurrected from goker's November 2014 Python 2-2-1 Backpropagation lab.
 */

export type ActivationKind = 'sigmoid' | 'tanh' | 'relu';
export type DatasetKind = 'classic-2014' | 'xor' | 'circle' | 'linear';

export interface Sample2D {
  x: number; // normalized to [-1, 1]
  y: number; // normalized to [-1, 1]
  target: number; // 0 or 1
}

export interface NeuronState {
  weights: number[];
  bias: number;
  z: number; // pre-activation
  a: number; // activation output
  delta: number; // backprop error signal
  lastGradW: number[];
  lastGradB: number;
}

export interface LayerState {
  neurons: NeuronState[];
  activation: ActivationKind;
}

function makeRng(seed?: number): () => number {
  if (seed === undefined) return Math.random;
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function activate(z: number, kind: ActivationKind): number {
  switch (kind) {
    case 'sigmoid':
      return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
    case 'tanh':
      return Math.tanh(z);
    case 'relu':
      return z > 0 ? z : 0.05 * z; // Leaky ReLU prevents dead neurons in tiny toy nets
  }
}

export function activateDerivative(z: number, a: number, kind: ActivationKind): number {
  switch (kind) {
    case 'sigmoid':
      return a * (1 - a);
    case 'tanh':
      return 1 - a * a;
    case 'relu':
      return z > 0 ? 1 : 0.05;
  }
}

/** Exact 30-point dataset from goker's November 2014 Python script, normalized to [-0.85, 0.85]. */
const RAW_2014: Array<[number, number, number]> = [
  [0.3, 3.5, 0], [0.35, 3.3, 0], [0.4, 3.6, 0], [1.2, 2.35, 0], [1.4, 2.15, 0], [1.4, 2.25, 0],
  [1.55, 2.7, 0], [2.15, 1.45, 0], [3.0, 0.65, 0], [3.4, 0.8, 0], [4.2, 1.0, 0], [4.25, 1.2, 0],
  [4.4, 1.45, 0], [4.6, 1.6, 0], [5.3, 1.9, 0], [5.55, 2.15, 0], [5.65, 2.2, 0], [5.85, 2.6, 0],
  [5.9, 2.75, 0], [5.95, 2.1, 0], [2.8, 1.5, 1], [2.85, 2.45, 1], [2.9, 2.0, 1], [3.0, 1.75, 1],
  [3.0, 2.25, 1], [3.1, 2.05, 1], [3.3, 1.55, 1], [3.35, 1.7, 1], [3.35, 1.85, 1], [3.45, 1.7, 1],
];

export function generateDataset(kind: DatasetKind, seed = 42): Sample2D[] {
  if (kind === 'classic-2014') {
    return RAW_2014.map(([x, y, target]) => ({
      x: ((x - 3.1) / 3.1) * 0.85,
      y: ((y - 2.1) / 1.7) * 0.85,
      target,
    }));
  }
  if (kind === 'xor') {
    return [
      { x: -0.65, y: -0.65, target: 0 },
      { x: -0.55, y: -0.75, target: 0 },
      { x: 0.65, y: 0.65, target: 0 },
      { x: 0.55, y: 0.75, target: 0 },
      { x: -0.65, y: 0.65, target: 1 },
      { x: -0.55, y: 0.75, target: 1 },
      { x: 0.65, y: -0.65, target: 1 },
      { x: 0.55, y: -0.75, target: 1 },
    ];
  }
  const rng = makeRng(seed);
  const pts: Sample2D[] = [];
  if (kind === 'circle') {
    for (let i = 0; i < 18; i++) {
      const a = (i / 18) * Math.PI * 2 + rng() * 0.2;
      const r = 0.14 + rng() * 0.2;
      pts.push({ x: Math.cos(a) * r, y: Math.sin(a) * r, target: 1 });
    }
    for (let i = 0; i < 24; i++) {
      const a = (i / 24) * Math.PI * 2 + rng() * 0.15;
      const r = 0.62 + rng() * 0.22;
      pts.push({ x: Math.cos(a) * r, y: Math.sin(a) * r, target: 0 });
    }
  } else {
    for (let i = 0; i < 20; i++) {
      const x = -0.8 + rng() * 1.6;
      const y = -0.8 + rng() * 1.6;
      pts.push({ x, y, target: x + y * 0.8 > 0.05 ? 1 : 0 });
    }
  }
  return pts;
}

export class NeuralNetwork {
  architecture: number[];
  hiddenActivation: ActivationKind;
  learningRate: number;
  layers: LayerState[] = [];
  lastInput: [number, number] = [0, 0];
  epoch = 0;
  lossHistory: number[] = [];
  private rng: () => number;

  constructor(options: {
    hiddenLayers?: number[];
    activation?: ActivationKind;
    learningRate?: number;
    seed?: number;
  } = {}) {
    this.architecture = [2, ...(options.hiddenLayers ?? [3]), 1];
    this.hiddenActivation = options.activation ?? 'tanh';
    this.learningRate = options.learningRate ?? 0.35;
    this.rng = makeRng(options.seed);
    this.initWeights();
  }

  initWeights(): void {
    this.layers = [];
    for (let l = 1; l < this.architecture.length; l++) {
      const fanIn = this.architecture[l - 1];
      const fanOut = this.architecture[l];
      const isOutput = l === this.architecture.length - 1;
      const scale = Math.sqrt(2 / (fanIn + fanOut));
      const neurons: NeuronState[] = [];
      for (let j = 0; j < fanOut; j++) {
        const weights = Array.from({ length: fanIn }, () => (this.rng() * 2 - 1) * scale * 1.4);
        neurons.push({
          weights,
          bias: (this.rng() * 2 - 1) * 0.35,
          z: 0,
          a: 0,
          delta: 0,
          lastGradW: Array(fanIn).fill(0),
          lastGradB: 0,
        });
      }
      this.layers.push({
        neurons,
        activation: isOutput ? 'sigmoid' : this.hiddenActivation,
      });
    }
    this.epoch = 0;
    this.lossHistory = [];
  }

  forward(x: number, y: number): number {
    this.lastInput = [x, y];
    let prev: number[] = [x, y];
    for (const layer of this.layers) {
      const next: number[] = [];
      for (const n of layer.neurons) {
        let z = n.bias;
        for (let i = 0; i < prev.length; i++) z += prev[i] * n.weights[i];
        n.z = z;
        n.a = activate(z, layer.activation);
        next.push(n.a);
      }
      prev = next;
    }
    return prev[0];
  }

  /** Train on a single sample via exact chain-rule backpropagation. */
  trainSample(sample: Sample2D): number {
    const out = this.forward(sample.x, sample.y);
    const err = out - sample.target;
    const loss = 0.5 * err * err;

    // Output layer delta
    const outLayer = this.layers[this.layers.length - 1];
    const outN = outLayer.neurons[0];
    outN.delta = err * activateDerivative(outN.z, outN.a, outLayer.activation);

    // Hidden layer deltas (backpropagate)
    for (let l = this.layers.length - 2; l >= 0; l--) {
      const layer = this.layers[l];
      const nextLayer = this.layers[l + 1];
      for (let i = 0; i < layer.neurons.length; i++) {
        let sum = 0;
        for (const nextN of nextLayer.neurons) {
          sum += nextN.weights[i] * nextN.delta;
        }
        const n = layer.neurons[i];
        n.delta = sum * activateDerivative(n.z, n.a, layer.activation);
      }
    }

    // Weight & bias updates
    for (let l = 0; l < this.layers.length; l++) {
      const inputs = l === 0 ? [sample.x, sample.y] : this.layers[l - 1].neurons.map((n) => n.a);
      for (const n of this.layers[l].neurons) {
        for (let i = 0; i < n.weights.length; i++) {
          const grad = n.delta * inputs[i];
          n.lastGradW[i] = grad;
          n.weights[i] -= this.learningRate * grad;
        }
        n.lastGradB = n.delta;
        n.bias -= this.learningRate * n.delta;
      }
    }

    return loss;
  }

  trainEpoch(dataset: Sample2D[]): { loss: number; accuracy: number } {
    let totalLoss = 0;
    for (const s of dataset) {
      totalLoss += this.trainSample(s);
    }
    this.epoch++;
    const avgLoss = dataset.length > 0 ? totalLoss / dataset.length : 0;
    this.lossHistory.push(avgLoss);
    if (this.lossHistory.length > 150) this.lossHistory.shift();
    return { loss: avgLoss, accuracy: this.evaluateAccuracy(dataset) };
  }

  evaluateAccuracy(dataset: Sample2D[]): number {
    if (dataset.length === 0) return 0;
    let correct = 0;
    for (const s of dataset) {
      const pred = this.forward(s.x, s.y) >= 0.5 ? 1 : 0;
      if (pred === s.target) correct++;
    }
    return correct / dataset.length;
  }
}
