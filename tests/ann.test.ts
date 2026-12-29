import { describe, expect, test } from 'bun:test';
import { NeuralNetwork, generateDataset } from '../src/ann';

describe('ann Backpropagation Engine', () => {
  test('solves non-linear XOR problem to 100% accuracy', () => {
    const data = generateDataset('xor', 42);
    const net = new NeuralNetwork({
      hiddenLayers: [4],
      activation: 'tanh',
      learningRate: 0.3,
      seed: 42,
    });

    for (let e = 0; e < 350; e++) net.trainEpoch(data);
    expect(net.evaluateAccuracy(data)).toBe(1);
    expect(net.lossHistory[net.lossHistory.length - 1]).toBeLessThan(0.02);
  });

  test('fits goker 2014 classic 30-point homework dataset', () => {
    const data = generateDataset('classic-2014', 42);
    const net = new NeuralNetwork({
      hiddenLayers: [4],
      activation: 'tanh',
      learningRate: 0.25,
      seed: 7,
    });

    for (let e = 0; e < 300; e++) net.trainEpoch(data);
    expect(net.evaluateAccuracy(data)).toBeGreaterThanOrEqual(0.9);
  });

  test('solves concentric circle dataset with 2 hidden layers', () => {
    const data = generateDataset('circle', 42);
    const net = new NeuralNetwork({
      hiddenLayers: [5, 3],
      activation: 'tanh',
      learningRate: 0.2,
      seed: 99,
    });

    for (let e = 0; e < 300; e++) net.trainEpoch(data);
    expect(net.evaluateAccuracy(data)).toBeGreaterThanOrEqual(0.95);
  });
});
