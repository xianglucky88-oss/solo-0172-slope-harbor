import { dot } from '../matrix/dot.js';
import { normalInnovations } from './innovations.js';
import { semidefiniteFactor } from './semidefinite.js';

export function drawPosterior(posterior, count, seed) {
  if (!Number.isInteger(count) || count < 0 || count > 20000) throw new RangeError('Invalid posterior draw count');
  const normal = normalInnovations(seed);
  const factor = semidefiniteFactor(posterior.covariance);
  return Array.from({ length: count }, () => {
    const innovation = posterior.means.map(normal);
    return factor.map((row, i) => posterior.means[i] + dot(row, innovation));
  });
}
