import assert from 'node:assert/strict';
import { fitIntegral, regionContrast, drawRegions, regionBatch, assembleRegions, reviewPrecision, withinTolerance } from '../src/index.js';

const config = { amplitude: 1.3, lengths: [0.9], mean: { intercept: 1.2, gradient: [0.4] } };
const evidence = [
  { id: 'value', x: [-0.2], y: 1.5, variance: 0.05 },
  { id: 'slope', x: [0.4], direction: [1], y: 0.7, variance: 0.03 },
];
const fitted = fitIntegral(evidence, config);
const system = fitted;

const TOL = { absolute: 1e-7, relative: 1e-6 };

// Split [lower, upper] into k adjacent equal-weight pieces (weight 1 each).
function split1(lower, upper, k, regionId, weight = 1) {
  const width = (upper - lower) / k;
  return Array.from({ length: k }, (_, i) => ({
    regionId,
    weight,
    lower: [lower + i * width],
    upper: [lower + (i + 1) * width],
  }));
}

const rectA = { lower: [-0.2], upper: [0.4] };
const rectB = { lower: [0.4], upper: [0.9] };

let passed = 0;
function test(name, fn) {
  fn();
  passed += 1;
  console.log(`  ok - ${name}`);
}

// 1. Split fragments reproduce whole-rectangle posterior at both precision tiers.
test('split fragments match whole rectangles at lower and higher tiers', () => {
  const fragments = [...split1(-0.2, 0.4, 3, 'A'), ...split1(0.4, 0.9, 5, 'B')];
  const result = regionBatch(fitted, fragments, {
    tolerances: TOL,
    changeThreshold: { mean: 1e-4, covariance: 1e-4 },
  });
  const whole = fitted.integrate([rectA, rectB], result.order);
  assert.deepEqual(result.regionIds, ['A', 'B']);
  result.means.forEach((mean, i) => assert.ok(withinTolerance(mean, whole.means[i], TOL)));
  for (let i = 0; i < 2; i += 1) {
    for (let j = 0; j < 2; j += 1) {
      assert.ok(withinTolerance(result.covariance[i][j], whole.covariance[i][j], TOL));
    }
  }
  assert.equal(result.precision.precisionConfirmed, true);
  assert.equal(result.precision.reason, 'confirmed');
});

// 2. Reordering and separate batches cannot change the identity-keyed assembly.
test('reordering and batching are invariant', () => {
  const fragments = [...split1(-0.2, 0.4, 4, 'A'), ...split1(0.4, 0.9, 2, 'B')];
  const shuffled = fragments.map((value, i) => [value, i]).sort((a, b) => ((a[1] * 37) % 7) - ((b[1] * 37) % 7)).map(([value]) => value);
  const one = assembleRegions(fitted, fragments, 8);
  const two = assembleRegions(fitted, shuffled, 8);
  assert.deepEqual(two.regionIds, one.regionIds);
  one.means.forEach((mean, i) => assert.equal(two.means[i], mean));
  for (let i = 0; i < 2; i += 1) for (let j = 0; j < 2; j += 1) assert.equal(two.covariance[i][j], one.covariance[i][j]);

  // Two independently delivered batches merged by identity equal the single batch.
  const batch1 = fragments.filter((f) => f.regionId === 'A');
  const batch2 = fragments.filter((f) => f.regionId === 'B');
  const merged = assembleRegions(fitted, [...batch1, ...batch2], 8);
  merged.means.forEach((mean, i) => assert.equal(mean, one.means[i]));
});

// 3. Negative weights and signed overlaps assemble linearly against an explicit reference.
test('signed weights assemble linearly', () => {
  // A minus an inner rectangle: integral(A) - integral(inner).
  const inner = { lower: [0.0], upper: [0.2] };
  const fragments = [
    { regionId: 'S', weight: 1, lower: rectA.lower, upper: rectA.upper },
    { regionId: 'S', weight: -1, lower: inner.lower, upper: inner.upper },
  ];
  const result = regionBatch(fitted, fragments, { tolerances: TOL });
  const joint = fitted.integrate([rectA, inner], 8);
  const expectedMean = joint.means[0] - joint.means[1];
  const expectedVar = joint.covariance[0][0] + joint.covariance[1][1] - 2 * joint.covariance[0][1];
  assert.ok(withinTolerance(result.means[0], expectedMean, TOL));
  assert.ok(withinTolerance(result.covariance[0][0], expectedVar, TOL));
});

// 4. Fully cancelled region -> exact zero mean, covariance and samples.
test('fully cancelled region is exactly zero', () => {
  const fragments = [
    ...split1(-0.2, 0.4, 2, 'A'),
    ...split1(-0.2, 0.4, 2, 'A', -1),
    { regionId: 'B', weight: 1, lower: rectB.lower, upper: rectB.upper },
  ];
  const result = regionBatch(fitted, fragments, { tolerances: TOL, draws: { count: 10, seed: 42 } });
  assert.deepEqual(result.cancelledRegions, ['A']);
  const a = result.regionIds.indexOf('A');
  const b = result.regionIds.indexOf('B');
  assert.equal(result.means[a], 0);
  for (let j = 0; j < 2; j += 1) {
    assert.equal(result.covariance[a][j], 0);
    assert.equal(result.covariance[j][a], 0);
  }
  assert.ok(Math.abs(result.means[b]) > 0);
  result.draws.draws.forEach((draw) => assert.equal(draw.value('A'), 0));
});

// 5. Contrast by region identity, including a self-contrast that collapses to zero.
test('region contrast and self-contrast', () => {
  const fragments = [...split1(-0.2, 0.4, 2, 'A'), ...split1(0.4, 0.9, 2, 'B')];
  const primary = assembleRegions(fitted, fragments, 8);
  const contrast = regionContrast(primary, { A: 1, B: -1 });
  assert.ok(withinTolerance(contrast.mean, primary.means[0] - primary.means[1], TOL));
  const expectedVar = primary.covariance[0][0] + primary.covariance[1][1] - 2 * primary.covariance[0][1];
  assert.ok(withinTolerance(contrast.variance, expectedVar, TOL));
  const selfContrast = regionContrast(primary, { A: 1, B: 0 });
  assert.throws(() => regionContrast(primary, { unknown: 1 }), RangeError);
  assert.ok(withinTolerance(selfContrast.mean, primary.means[0], TOL));

  // A duplicated whole rectangle forms a rank-deficient joint; A-minus-A is exactly zero.
  const dup = assembleRegions(fitted, [
    { regionId: 'A', weight: 1, lower: rectA.lower, upper: rectA.upper },
    { regionId: 'A2', weight: 1, lower: rectA.lower, upper: rectA.upper },
  ], 8);
  const zeroContrast = regionContrast(dup, { A: 1, A2: -1 });
  assert.equal(zeroContrast.mean, 0);
  assert.equal(zeroContrast.variance, 0);
});

// 6. Same-seed draws reproduce; repeated identity references share one sampled value.
test('draws reproduce by seed and share repeated references', () => {
  const fragments = [...split1(-0.2, 0.4, 3, 'A'), ...split1(0.4, 0.9, 3, 'B')];
  const primary = assembleRegions(fitted, fragments, 8);
  const first = drawRegions(primary, 25, 7);
  const second = drawRegions(primary, 25, 7);
  assert.deepEqual(first.vectors, second.vectors);
  const indexA = first.regionIds.indexOf('A');
  first.draws.forEach((draw) => {
    assert.equal(draw.value('A'), draw.value('A')); // identity map returns the same sample
    assert.equal(draw.value('A'), draw.vector[indexA]);
  });
  assert.throws(() => drawRegions(primary, -1, 7), RangeError);
});

// 7. Precision audit identifies the tier and region of the first mismatch.
test('audit reports first mismatching tier and region', () => {
  const fragments = [...split1(-0.2, 0.4, 2, 'A'), ...split1(0.4, 0.9, 2, 'B')];
  const lower = assembleRegions(fitted, fragments, 4);
  const higher = assembleRegions(fitted, fragments, 8);
  // Tamper the lower-tier reference mean of region B; the audit must localise it.
  const badLowerReference = {
    regionIds: [...lower.regionIds],
    means: [...lower.means],
    covariance: lower.covariance.map((row) => [...row]),
    order: 4,
  };
  badLowerReference.means[badLowerReference.regionIds.indexOf('B')] += 0.5;
  const result = reviewPrecision(
    { lower, higher },
    { lower: badLowerReference, higher },
    { tolerances: TOL },
  );
  assert.equal(result.precisionConfirmed, false);
  assert.equal(result.reason, 'lower-tier-mismatch');
  assert.equal(result.lower.firstMismatch.kind, 'mean');
  assert.equal(result.lower.firstMismatch.tier, 4);
  assert.equal(result.lower.firstMismatch.region, 'B');

  // A covariance tamper on a region pair is localised as a covariance mismatch.
  const pairReference = {
    regionIds: [...lower.regionIds],
    means: [...lower.means],
    covariance: lower.covariance.map((row) => [...row]),
    order: 4,
  };
  pairReference.covariance[1][0] += 0.5;
  pairReference.covariance[0][1] = pairReference.covariance[1][0];
  const pairResult = reviewPrecision(
    { lower, higher },
    { lower: pairReference, higher },
    { tolerances: TOL },
  );
  assert.equal(pairResult.precisionConfirmed, false);
  assert.equal(pairResult.lower.firstMismatch.kind, 'covariance');
  assert.deepEqual(pairResult.lower.firstMismatch.pair, ['B', 'A']);
});

// 8. High tier outside the budget leaves precision unconfirmed rather than trusted.
test('budget exhaustion marks precision unconfirmed', () => {
  const fragments = [...split1(-0.2, 0.4, 4, 'A'), ...split1(0.4, 0.9, 4, 'B')];
  const result = regionBatch(fitted, fragments, { tolerances: TOL, nodeBudget: 20 });
  assert.equal(result.tiers.higher, null);
  assert.equal(result.precision.precisionConfirmed, false);
  assert.equal(result.precision.reason, 'high-tier-unavailable');
  assert.equal(result.order, 4); // falls back to the trustworthy coarse tier
});

// 9. Change gate flags covariance movement even when the mean is stable.
test('change threshold flags covariance despite stable mean', () => {
  const fragments = [...split1(-0.2, 0.4, 2, 'A'), ...split1(0.4, 0.9, 2, 'B')];
  const result = regionBatch(fitted, fragments, {
    tolerances: TOL,
    changeThreshold: { mean: 1, covariance: 1e-12 }, // mean gate loose, covariance gate tight
  });
  assert.equal(result.precision.precisionConfirmed, false);
  assert.equal(result.precision.reason, 'tier-shift-exceeds-threshold');
  assert.ok(result.precision.shiftFlags.some((flag) => flag.kind === 'covariance'));
  assert.ok(!result.precision.shiftFlags.some((flag) => flag.kind === 'mean'));
});

// 10. Peak working memory grows below quadratic in the fragment count.
test('peak working memory is sub-quadratic in fragment count', () => {
  const sizes = [8, 16, 32, 64];
  const peaks = sizes.map((fragmentsPerRegion) => {
    const fragments = [
      ...split1(-0.2, 0.4, fragmentsPerRegion, 'A'),
      ...split1(0.4, 0.9, fragmentsPerRegion, 'B'),
    ];
    return assembleRegions(fitted, fragments, 8).memory.peakBytes;
  });
  // Fit log(peak) ~= a + p log(F). Require exponent p < 2 with margin on every interval.
  for (let i = 1; i < sizes.length; i += 1) {
    const growthF = sizes[i] / sizes[i - 1];
    const growthPeak = peaks[i] / peaks[i - 1];
    const exponent = Math.log(growthPeak) / Math.log(growthF);
    assert.ok(exponent < 1.5, `expected sub-quadratic growth, got exponent ${exponent}`);
  }
  // Peak scratch is bounded by the largest two fragment node sets, not by fragment count.
  assert.ok(peaks[peaks.length - 1] < 4 * peaks[0]);
});

// 11. Two-dimensional split rectangles align with whole rectangles.
test('two-dimensional fragments align with whole rectangles', () => {
  const cfg2 = { amplitude: 1.1, lengths: [0.8, 1.2], mean: { intercept: 0.6, gradient: [0.2, -0.1] } };
  const ev2 = [
    { id: 'v1', x: [0, 0], y: 1.0, variance: 0.05 },
    { id: 'v2', x: [1, 1], y: 1.4, variance: 0.05 },
  ];
  const fit2 = fitIntegral(ev2, cfg2);
  const wholeRect = { lower: [0, 0], upper: [1, 1] };
  const cut = 0.5;
  const fragments = [
    { regionId: 'R', weight: 1, lower: [0, 0], upper: [cut, 1] },
    { regionId: 'R', weight: 1, lower: [cut, 0], upper: [1, 1] },
  ];
  const result = regionBatch(fit2, fragments, { tolerances: { absolute: 1e-6, relative: 1e-6 } });
  const whole = fit2.integrate([wholeRect], result.order);
  assert.ok(withinTolerance(result.means[0], whole.means[0], { absolute: 1e-6, relative: 1e-6 }));
  assert.ok(withinTolerance(result.covariance[0][0], whole.covariance[0][0], { absolute: 1e-6, relative: 1e-6 }));
  assert.equal(result.precision.precisionConfirmed, true);
});

// 12. Residency categories are reported separately from working memory.
test('residency is itemized and distinct from working memory', () => {
  const fragments = [...split1(-0.2, 0.4, 2, 'A'), ...split1(0.4, 0.9, 2, 'B')];
  const result = regionBatch(fitted, fragments, { tolerances: TOL, draws: { count: 5, seed: 1 } });
  const { residency, working } = result.memory;
  assert.ok(residency.systemBytes > 0);
  assert.ok(residency.inputBytes > 0);
  assert.ok(residency.outputBytes > 0);
  assert.ok(working.peakBytes > 0);
  assert.equal(typeof working.peakBytes, 'number');
});

// 13. A requested contrast computed from fragments matches the whole-rectangle contrast.
test('contrast from fragments matches whole-rectangle contrast at both tiers', () => {
  const fragments = [...split1(-0.2, 0.4, 3, 'A'), ...split1(0.4, 0.9, 3, 'B')];
  const result = regionBatch(fitted, fragments, {
    tolerances: TOL,
    contrasts: [{ id: 'a-minus-b', coefficients: { A: 1, B: -1 } }],
  });
  const whole = fitted.integrate([rectA, rectB], result.order);
  const expectedMean = whole.means[0] - whole.means[1];
  const expectedVar = whole.covariance[0][0] + whole.covariance[1][1] - 2 * whole.covariance[0][1];
  const contrast = result.contrasts[0];
  assert.equal(contrast.id, 'a-minus-b');
  assert.ok(Number.isFinite(contrast.mean));
  assert.ok(Number.isFinite(contrast.variance));
  assert.equal(contrast.weights.length, 2);
  assert.ok(withinTolerance(contrast.mean, expectedMean, TOL));
  assert.ok(withinTolerance(contrast.variance, expectedVar, TOL));
  assert.equal(result.precision.precisionConfirmed, true);
});

// 14. Repeated region references across requests share one draw and stay reproducible.
test('repeated region identity shares one draw value across references', () => {
  const fragments = [...split1(-0.2, 0.4, 2, 'A'), ...split1(0.4, 0.9, 2, 'B')];
  const result = regionBatch(fitted, fragments, { tolerances: TOL, draws: { count: 8, seed: 99 } });
  const again = regionBatch(fitted, fragments, { tolerances: TOL, draws: { count: 8, seed: 99 } });
  assert.deepEqual(result.draws.vectors, again.draws.vectors);
  result.draws.draws.forEach((draw) => {
    // Two logical references to the same regionId must return the identical value.
    assert.equal(draw.value('B'), draw.value('B'));
  });
});

// 15. Three-dimensional fragments (the supported maximum) align with the whole box.
test('three-dimensional fragments align with the whole box', () => {
  const cfg3 = { amplitude: 1.0, lengths: [0.7, 0.9, 1.1], mean: { intercept: 0.5, gradient: [0.1, 0.2, -0.1] } };
  const ev3 = [
    { id: 'v1', x: [0, 0, 0], y: 0.9, variance: 0.05 },
    { id: 'v2', x: [1, 1, 1], y: 1.3, variance: 0.05 },
  ];
  const fit3 = fitIntegral(ev3, cfg3);
  const wholeBox = { lower: [0, 0, 0], upper: [1, 1, 1] };
  const cut = 0.5;
  const fragments = [
    { regionId: 'cube', weight: 1, lower: [0, 0, 0], upper: [cut, 1, 1] },
    { regionId: 'cube', weight: 1, lower: [cut, 0, 0], upper: [1, 1, 1] },
  ];
  const result = regionBatch(fit3, fragments, { tolerances: { absolute: 1e-5, relative: 1e-5 } });
  const whole = fit3.integrate([wholeBox], result.order);
  assert.ok(withinTolerance(result.means[0], whole.means[0], { absolute: 1e-5, relative: 1e-5 }));
  assert.ok(withinTolerance(result.covariance[0][0], whole.covariance[0][0], { absolute: 1e-5, relative: 1e-5 }));
  assert.equal(result.precision.precisionConfirmed, true);
});

// 16. Invalid fragments are rejected rather than silently mis-assembled.
test('invalid fragments and options are rejected', () => {
  assert.throws(() => fitted.regions([{ regionId: '', weight: 1, lower: [0], upper: [1] }]), RangeError);
  assert.throws(() => fitted.regions([{ regionId: 'A', weight: 1, lower: [1], upper: [0] }]), RangeError);
  assert.throws(() => fitted.regions([{ regionId: 'A', weight: 1, lower: [0, 0], upper: [1, 1] }]), RangeError);
  assert.throws(() => fitted.regions([{ regionId: 'A', weight: NaN, lower: [0], upper: [1] }]), RangeError);
  assert.throws(() => fitted.regions([{ regionId: 'A', weight: 1, lower: [0], upper: [1] }], { orders: { lower: 8, higher: 4 } }), RangeError);
});

console.log(`\n${passed} tests passed`);
