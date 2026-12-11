import { dot } from '../matrix/dot.js';

// Linear contrast over region identities.
//
// `spec` maps regionId -> signed coefficient, e.g. { north: 1, south: -1 }. Unknown
// region identifiers and non-finite coefficients are rejected. A contrast between two
// references to the same logical region, or over a fully cancelled region, collapses to
// mean zero and variance zero by construction.
export function regionContrast(assembled, spec) {
  if (spec === null || typeof spec !== 'object') throw new RangeError('Contrast requires a coefficient map');
  const index = new Map(assembled.regionIds.map((id, i) => [id, i]));
  const weights = new Array(assembled.regionIds.length).fill(0);
  for (const [id, coefficient] of Object.entries(spec)) {
    if (!index.has(id)) throw new RangeError(`Unknown region in contrast: ${id}`);
    if (!Number.isFinite(coefficient)) throw new RangeError('Contrast coefficient must be finite');
    weights[index.get(id)] = coefficient;
  }
  const projected = assembled.covariance.map((row) => dot(row, weights));
  const variance = dot(weights, projected);
  const scale = projected.reduce((sum, value, i) => sum + Math.abs(value * weights[i]), 0);
  if (variance < -128 * Number.EPSILON * scale) throw new RangeError('Negative contrast variance');
  return {
    mean: dot(weights, assembled.means),
    variance: Math.max(0, variance),
    regionIds: assembled.regionIds,
    weights,
  };
}
