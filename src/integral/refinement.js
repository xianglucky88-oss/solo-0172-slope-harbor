import { jointIntegrals } from './joint.js';

export function compareOrders(system, regions, coarse = 4, fine = 8) {
  if (coarse >= fine) throw new RangeError('Fine integration order must exceed the coarse order');
  const lower = jointIntegrals(system, regions, coarse);
  const higher = jointIntegrals(system, regions, fine);
  return { lower, higher, meanShift: higher.means.map((mean, i) => mean - lower.means[i]),
    covarianceShift: higher.covariance.map((row, i) => row.map((value, j) => value - lower.covariance[i][j])) };
}
