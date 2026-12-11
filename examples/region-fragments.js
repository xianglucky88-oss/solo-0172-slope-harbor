import assert from 'node:assert/strict';
import { fitIntegral, withinTolerance } from '../src/index.js';

const config = { amplitude: 1.3, lengths: [0.9], mean: { intercept: 1.2, gradient: [0.4] } };
const evidence = [
  { id: 'value', x: [-0.2], y: 1.5, variance: 0.05 },
  { id: 'slope', x: [0.4], direction: [1], y: 0.7, variance: 0.03 },
];
const fitted = fitIntegral(evidence, config);
const TOL = { absolute: 1e-7, relative: 1e-6 };

function split1(lower, upper, k, regionId, weight = 1) {
  const width = (upper - lower) / k;
  return Array.from({ length: k }, (_, i) => ({
    regionId, weight, lower: [lower + i * width], upper: [lower + (i + 1) * width],
  }));
}

const rectA = { lower: [-0.2], upper: [0.4] };
const rectB = { lower: [0.4], upper: [0.9] };

const workflows = {
  // Split rectangles delivered in fragments must reproduce whole-rectangle queries at
  // both precision tiers, keyed by region identity.
  assembly() {
    const fragments = [...split1(-0.2, 0.4, 3, 'north'), ...split1(0.4, 0.9, 5, 'south')];
    const result = fitted.regions(fragments, {
      tolerances: TOL,
      changeThreshold: { mean: 1e-5, covariance: 1e-5 },
      contrasts: [{ id: 'north-south', coefficients: { north: 1, south: -1 } }],
      draws: { count: 4, seed: 2026 },
    });
    const whole = fitted.integrate([rectA, rectB], result.order);
    result.means.forEach((mean, i) => assert.ok(withinTolerance(mean, whole.means[i], TOL)));
    assert.equal(result.precision.precisionConfirmed, true);
    assert.equal(result.precision.reason, 'confirmed');
    assert.ok(Number.isFinite(result.contrasts[0].variance));
    return {
      regionIds: result.regionIds,
      order: result.order,
      means: result.means,
      precision: result.precision.reason,
      contrastMean: result.contrasts[0].mean,
      draw: result.draws.vectors[0],
    };
  },

  // Reordering fragments cannot change the identity-keyed assembly.
  reorder() {
    const fragments = [...split1(-0.2, 0.4, 4, 'north'), ...split1(0.4, 0.9, 2, 'south')];
    const shuffled = fragments
      .map((fragment, i) => [fragment, i])
      .sort((a, b) => ((a[1] * 37) % 7) - ((b[1] * 37) % 7))
      .map(([fragment]) => fragment);
    const one = fitted.regions(fragments, { tolerances: TOL });
    const two = fitted.regions(shuffled, { tolerances: TOL });
    assert.deepEqual(two.means, one.means);
    assert.deepEqual(two.covariance, one.covariance);
    return { means: one.means, reorderedMeans: two.means };
  },

  // Fully cancelled region collapses to exact zero mean, covariance and draws.
  cancellation() {
    const fragments = [
      ...split1(-0.2, 0.4, 2, 'gone'),
      ...split1(-0.2, 0.4, 2, 'gone', -1),
      { regionId: 'kept', weight: 1, lower: rectB.lower, upper: rectB.upper },
    ];
    const result = fitted.regions(fragments, { tolerances: TOL, draws: { count: 3, seed: 7 } });
    assert.deepEqual(result.cancelledRegions, ['gone']);
    const gone = result.regionIds.indexOf('gone');
    assert.equal(result.means[gone], 0);
    result.draws.draws.forEach((draw) => assert.equal(draw.value('gone'), 0));
    return { cancelled: result.cancelledRegions, keptMean: result.means[result.regionIds.indexOf('kept')] };
  },

  // Same seed reproduces draws; repeated references to one region share the sample.
  reproducibleDraws() {
    const fragments = [...split1(-0.2, 0.4, 3, 'north'), ...split1(0.4, 0.9, 3, 'south')];
    const options = { tolerances: TOL, draws: { count: 6, seed: 4242 } };
    const first = fitted.regions(fragments, options).draws.vectors;
    const second = fitted.regions(fragments, options).draws.vectors;
    assert.deepEqual(first, second);
    return { draws: first.length, first };
  },

  // When the high tier cannot fit the budget, precision is reported as unconfirmed.
  budgetUnconfirmed() {
    const fragments = [...split1(-0.2, 0.4, 4, 'north'), ...split1(0.4, 0.9, 4, 'south')];
    const result = fitted.regions(fragments, { tolerances: TOL, nodeBudget: 16 });
    assert.equal(result.tiers.higher, null);
    assert.equal(result.precision.precisionConfirmed, false);
    assert.equal(result.precision.reason, 'high-tier-unavailable');
    return { reason: result.precision.reason, fallbackOrder: result.order };
  },

  // Working memory residency is itemized separately from the fixed system and outputs.
  memory() {
    const fragments = [...split1(-0.2, 0.4, 8, 'north'), ...split1(0.4, 0.9, 8, 'south')];
    const result = fitted.regions(fragments, { tolerances: TOL });
    const { residency, working } = result.memory;
    assert.ok(residency.systemBytes > 0 && residency.inputBytes > 0 && residency.outputBytes > 0);
    return { residency, peakWorkingBytes: working.peakBytes, scaling: result.memory.scaling };
  },
};

const selected = process.argv[2] ?? 'all';
const names = selected === 'all' ? Object.keys(workflows) : [selected];
for (const name of names) {
  if (!Object.hasOwn(workflows, name)) throw new Error(`Unknown workflow: ${name}`);
  console.log(JSON.stringify({ workflow: name, result: workflows[name]() }));
}
