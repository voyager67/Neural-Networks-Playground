import test from 'node:test';
import assert from 'node:assert/strict';
import { MLP, createDataset, splitDataset, detectOverfitting, l2Penalty, evaluate, parameterCount, activate, activationDerivative, binaryCrossEntropy, csvForDataset } from './ml-engine.js';

test('synthetic datasets are deterministic and labels are binary', () => {
  for (const kind of ['xor', 'circles', 'spiral', 'moons', 'blobs']) {
    const a = createDataset(kind, 100, 123, 0.1);
    const b = createDataset(kind, 100, 123, 0.1);
    assert.equal(a.X.length, 100);
    assert.equal(a.y.length, 100);
    assert.deepEqual(a, b);
    assert.ok(a.y.every(v => v === 0 || v === 1));
    assert.ok(a.X.every(p => p.length === 2 && p.every(Number.isFinite)));
  }
});

test('stratified train/validation split is deterministic, disjoint, and balanced', () => {
  const data = createDataset('xor', 200, 42, 0.1);
  const splitA = splitDataset(data, 0.2, 42);
  const splitB = splitDataset(data, 0.2, 42);
  assert.deepEqual(splitA, splitB);
  assert.equal(splitA.trainX.length + splitA.valX.length, 200);
  assert.ok(splitA.valX.length >= 38 && splitA.valX.length <= 42);
  assert.ok(splitA.valY.some(v => v === 0) && splitA.valY.some(v => v === 1));
  const overlap = splitA.trainIndices.filter(i => splitA.valIndices.includes(i));
  assert.equal(overlap.length, 0);

  const noVal = splitDataset(data, 0, 42);
  assert.equal(noVal.valX.length, 0);
  assert.equal(noVal.trainX.length, 200);
});

test('MLP shapes, parameter count and predictions are valid', () => {
  const model = new MLP({ hidden: [6, 4], seed: 7 });
  assert.deepEqual(model.layerSizes, [2, 6, 4, 1]);
  assert.equal(parameterCount(model), (2 + 1) * 6 + (6 + 1) * 4 + (4 + 1));
  const p = model.forward([0.1, -0.3]);
  assert.ok(p >= 0 && p <= 1);
  assert.ok(Number.isFinite(p));
});

test('all supported activation functions and derivatives are finite', () => {
  for (const name of ['sigmoid', 'tanh', 'relu', 'leaky-relu']) {
    const a = activate(-0.5, name);
    const d = activationDerivative(-0.5, a, name);
    assert.ok(Number.isFinite(a));
    assert.ok(Number.isFinite(d));
  }
  assert.ok(Math.abs(binaryCrossEntropy(0.9, 1) - 0.1053605) < 1e-5);
});

test('one epoch updates parameters for every optimizer without non-finite values', () => {
  const data = createDataset('xor', 80, 42, 0.1);
  for (const optimizer of ['sgd', 'momentum', 'adam']) {
    const model = new MLP({ hidden: [8, 8], optimizer, seed: 12 });
    const before = JSON.stringify(model.weights);
    const metrics = model.trainEpoch(data.X, data.y, { batchSize: 20 });
    assert.notEqual(JSON.stringify(model.weights), before);
    assert.ok(Number.isFinite(metrics.loss));
    assert.ok(metrics.loss >= 0);
    assert.ok(metrics.accuracy >= 0 && metrics.accuracy <= 1);
    assert.ok(model.weights.flat(2).every(Number.isFinite));
    assert.ok(model.lastGradients.flat(2).every(Number.isFinite));
  }
});

test('training learns a simple XOR boundary better than its initial state', () => {
  const data = createDataset('xor', 240, 42, 0.08);
  const model = new MLP({ hidden: [8, 8], activation: 'tanh', optimizer: 'adam', learningRate: 0.025, seed: 42 });
  const before = evaluate(model, data.X, data.y);
  for (let i = 0; i < 100; i++) model.trainEpoch(data.X, data.y, { batchSize: 24 });
  const after = evaluate(model, data.X, data.y);
  assert.ok(after.loss < before.loss * 0.72, `Expected loss to improve: ${before.loss} -> ${after.loss}`);
  assert.ok(after.accuracy > before.accuracy);
});

test('model JSON export/import preserves predictions and regularisation settings', () => {
  const data = createDataset('moons', 40, 17, 0.1);
  const model = new MLP({ hidden: [5, 3], l2: 0.01, dropout: 0.2, seed: 17 });
  for (let i = 0; i < 3; i++) model.trainEpoch(data.X, data.y);
  const restored = MLP.fromJSON(JSON.parse(JSON.stringify(model.toJSON())));
  assert.equal(restored.l2, 0.01);
  assert.equal(restored.dropout, 0.2);
  for (const point of data.X.slice(0, 10)) assert.ok(Math.abs(model.forward(point) - restored.forward(point)) < 1e-10);
  assert.throws(() => MLP.fromJSON({ format: 'other' }), /not a supported/);
});

test('dataset CSV has a stable header and one row per example', () => {
  const data = createDataset('blobs', 32, 9, 0.1);
  const csv = csvForDataset(data).split('\n');
  assert.equal(csv[0], 'x1,x2,label');
  assert.equal(csv.length, 33);
});

test('backpropagated gradient matches a finite-difference estimate', () => {
  const model = new MLP({ hidden: [3], activation: 'tanh', optimizer: 'sgd', seed: 3 });
  const x = [0.21, -0.34], target = 1, epsilon = 1e-5;
  const analytic = model.gradientsFor(x, target).gradients[0][0][0];
  const original = model.weights[0][0][0];
  model.weights[0][0][0] = original + epsilon;
  const high = binaryCrossEntropy(model.forward(x), target);
  model.weights[0][0][0] = original - epsilon;
  const low = binaryCrossEntropy(model.forward(x), target);
  model.weights[0][0][0] = original;
  const numeric = (high - low) / (2 * epsilon);
  assert.ok(Math.abs(analytic - numeric) < 1e-5, `analytic ${analytic}, numeric ${numeric}`);
});

test('L2 weight decay gradient matches finite-difference objective and excludes biases', () => {
  const model = new MLP({ hidden: [4], activation: 'tanh', optimizer: 'sgd', l2: 0.03, seed: 9 });
  const x = [0.42, -0.18], target = 0, epsilon = 1e-5;
  const grads = model.gradientsFor(x, target).gradients;
  const totalObj = () => binaryCrossEntropy(model.forward(x), target) + l2Penalty(model);

  // Check weight gradient (includes L2)
  const origW = model.weights[0][1][0];
  model.weights[0][1][0] = origW + epsilon;
  const hiW = totalObj();
  model.weights[0][1][0] = origW - epsilon;
  const loW = totalObj();
  model.weights[0][1][0] = origW;
  const numericW = (hiW - loW) / (2 * epsilon);
  assert.ok(Math.abs(grads[0][1][0] - numericW) < 1e-5, `weight analytic ${grads[0][1][0]}, numeric ${numericW}`);

  // Check bias gradient (excludes L2)
  const biasIdx = model.weights[0][1].length - 1;
  const origB = model.weights[0][1][biasIdx];
  model.weights[0][1][biasIdx] = origB + epsilon;
  const hiB = totalObj();
  model.weights[0][1][biasIdx] = origB - epsilon;
  const loB = totalObj();
  model.weights[0][1][biasIdx] = origB;
  const numericB = (hiB - loB) / (2 * epsilon);
  assert.ok(Math.abs(grads[0][1][biasIdx] - numericB) < 1e-5, `bias analytic ${grads[0][1][biasIdx]}, numeric ${numericB}`);
});

test('inverted dropout is active during training and disabled during inference', () => {
  const model = new MLP({ hidden: [12, 12], activation: 'tanh', dropout: 0.4, seed: 21 });
  const x = [0.5, -0.5];
  const eval1 = model.forward(x, { training: false });
  const eval2 = model.forward(x, { training: false });
  assert.equal(eval1, eval2);

  const trainOutputs = new Set();
  for (let i = 0; i < 15; i++) trainOutputs.add(model.forward(x, { training: true }).toFixed(6));
  assert.ok(trainOutputs.size > 1, 'Expected stochastic outputs when dropout is active during training');
});

test('overfitting detector distinguishes healthy generalisation from overfitting risk', () => {
  const healthy = Array.from({ length: 12 }, (_, i) => ({ loss: 0.6 - i * 0.03, valLoss: 0.62 - i * 0.03, accuracy: 0.85, valAccuracy: 0.84 }));
  assert.equal(detectOverfitting(healthy).status, 'healthy');

  const overfit = Array.from({ length: 14 }, (_, i) => ({
    loss: Math.max(0.05, 0.6 - i * 0.045),
    valLoss: i < 6 ? 0.6 - i * 0.04 : 0.36 + (i - 6) * 0.04,
    accuracy: 0.96,
    valAccuracy: 0.72,
  }));
  assert.equal(detectOverfitting(overfit).status, 'overfitting');
});

test('invalid model configuration is rejected early', () => {
  assert.throws(() => new MLP({ hidden: [1, 4] }), /1–4 hidden layers/);
  assert.throws(() => new MLP({ hidden: [4], activation: 'mystery' }), /Unsupported activation/);
  assert.throws(() => new MLP({ hidden: [4], l2: -0.1 }), /L2 regularization/);
  assert.throws(() => new MLP({ hidden: [4], dropout: 0.9 }), /Dropout rate/);
});
