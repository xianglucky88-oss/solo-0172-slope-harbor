import { dot } from '../matrix/dot.js';
import { location } from '../observations/location.js';

export function linearContrast(posterior, coefficients) {
  const weights = location(coefficients, posterior.means.length);
  const projected = posterior.covariance.map((row) => dot(row, weights));
  const variance = dot(weights, projected);
  const scale = projected.reduce((sum, value, i) => sum + Math.abs(value * weights[i]), 0);
  if (variance < -128 * Number.EPSILON * scale) throw new RangeError('Negative contrast variance');
  return { mean: dot(weights, posterior.means), variance: Math.max(0, variance) };
}
