import { symmetric } from '../matrix/symmetric.js';
import { dot } from '../matrix/dot.js';

export function posteriorCovariance(query, projections, kernel) {
  return symmetric(query.length, (i, j) => {
    const prior = kernel(query[i], query[j]);
    const reduction = dot(projections[i].projected, projections[j].projected);
    const posterior = prior - reduction;
    if (!Number.isFinite(posterior)) throw new RangeError('Non-finite posterior covariance');
    if (i === j && posterior < 0) {
      if (posterior < -128 * Number.EPSILON * Math.max(Math.abs(prior), Math.abs(reduction))) throw new RangeError('Negative posterior variance');
      return 0;
    }
    return posterior;
  }).map((row) => Array.from(row));
}
