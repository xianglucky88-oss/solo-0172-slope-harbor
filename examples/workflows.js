import assert from 'node:assert/strict';

function close(value, expected, tolerance = 1e-8) {
  assert.ok(Math.abs(value - expected) <= tolerance, `Expected ${value} within ${tolerance} of ${expected}`);
}

import { fitIntegral, linearContrast, credibleBands, drawPosterior } from '../src/index.js';

const config = { amplitude: 1.3, lengths: [0.9], mean: { intercept: 1.2, gradient: [0.4] } };
const evidence = [
  { id: 'value', x: [-0.2], y: 1.5, variance: 0.05 },
  { id: 'slope', x: [0.4], direction: [1], y: 0.7, variance: 0.03 },
];
const regions = [{ lower: [-0.2], upper: [0.4] }, { lower: [0.4], upper: [0.9] }];
const fitted = () => fitIntegral(evidence, config);
const workflows = {
  integral() {
    const [a, b] = regions;
    const joint = fitted().integrate([a, b, { lower: a.lower, upper: b.upper }], 8);
    close(joint.means[0] + joint.means[1], joint.means[2]);
    close(joint.covariance[0][0] + joint.covariance[1][1] + 2 * joint.covariance[0][1], joint.covariance[2][2]);
    assert.throws(() => fitted().integrate([{ lower: [1], upper: [0] }]), RangeError);
    return joint;
  },
  refinement() {
    const report = fitted().refine(regions, 4, 8);
    assert.equal(report.higher.evaluationsPerRegion, 8);
    report.meanShift.forEach((shift) => close(shift, 0, 1e-5));
    assert.throws(() => fitted().refine(regions, 6, 4), RangeError);
    return report;
  },
  contrast() {
    const joint = fitted().integrate([regions[0], regions[0]]);
    const result = linearContrast(joint, [1, -1]);
    close(result.mean, 0);
    close(result.variance, 0);
    return result;
  },
  draws() {
    const joint = fitted().integrate([regions[0], regions[0]]);
    const draws = drawPosterior(joint, 20, 6);
    assert.deepEqual(draws, drawPosterior(joint, 20, 6));
    draws.forEach(([first, second]) => close(first, second));
    return { draws: draws.length, first: draws[0] };
  },
  bands() {
    const joint = fitted().integrate(regions);
    const bands = credibleBands(joint, 2);
    close(bands[0].upper - bands[0].lower, 4 * Math.sqrt(joint.covariance[0][0]));
    return bands;
  },
  direction() {
    const joint = fitted().points([{ x: [0.2], direction: [1] }, { x: [0.2], direction: [-2] }]);
    close(joint.means[1], -2 * joint.means[0]);
    close(joint.covariance[0][1], -2 * joint.covariance[0][0]);
    assert.throws(() => fitted().points([{ x: [0.2], direction: [0] }]), RangeError);
    return joint;
  },
  holdout() {
    const result = fitted().validate([{ id: 'new', x: [0.7], y: 2.2, variance: 0.1 }]);
    assert.ok(Number.isFinite(result.meanLoss));
    assert.throws(() => fitted().validate([evidence[0]]), RangeError);
    return result;
  },
  leaveone() {
    const rows = fitted().leaveOneOut();
    const { y, variance, id, ...target } = evidence[0];
    const heldOut = fitIntegral(evidence.slice(1), config).points([target]);
    close(rows[0].mean, heldOut.means[0]);
    close(rows[0].variance, heldOut.covariance[0][0] + variance);
    return rows;
  },
  factor() {
    const model = fitIntegral([evidence[0], { ...evidence[0], id: 'duplicate-location', variance: 0 }, { ...evidence[0], id: 'other-copy', variance: 0 }], config);
    const report = model.diagnostics();
    assert.ok(report.jitter > 0);
    close(report.reconstructionError, 0);
    assert.ok(Number.isFinite(model.likelihood().logLikelihood));
    return report;
  },
};

const selected = process.argv[2] ?? 'all';
const names = selected === 'all' ? Object.keys(workflows) : [selected];
for (const name of names) {
  if (!Object.hasOwn(workflows, name)) throw new Error(`Unknown workflow: ${name}`);
  console.log(JSON.stringify({ workflow: name, result: workflows[name]() }));
}
