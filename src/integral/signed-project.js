import { compensatedSum } from './accumulate.js';
import { dot } from '../matrix/dot.js';
import { forwardSolve } from '../matrix/forward.js';

// Posterior projection of one signed quadrature node set.
//
// Node weights already include the fragment multiplicity (and may be negative). Because
// the GP posterior mean and cross-covariance are linear in the integration measure, a
// weighted union of fragments is assembled simply by summing their signed projections.
export function projectSignedNodes(system, nodes) {
  const mean = compensatedSum();
  for (const node of nodes) mean.add(node.weight * system.mean(node));
  const cross = new Array(system.rows.length);
  for (let r = 0; r < system.rows.length; r += 1) {
    const total = compensatedSum();
    for (const node of nodes) total.add(node.weight * system.kernel(system.rows[r], node));
    cross[r] = total.value();
  }
  const conditionalMean = mean.value() + dot(cross, system.alpha);
  if (!Number.isFinite(conditionalMean)) throw new RangeError('Integral mean exceeds numeric range');
  return { mean: conditionalMean, projection: forwardSolve(system.factor, cross) };
}

// Add a signed projection into a region accumulator.
export function addProjection(into, extra) {
  into.mean += extra.mean;
  for (let i = 0; i < into.projection.length; i += 1) into.projection[i] += extra.projection[i];
}
