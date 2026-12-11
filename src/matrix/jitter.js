import { cholesky } from './cholesky.js';

export function guardedFactor(gram, relativeLimit = 1e-8) {
  if (!(relativeLimit >= 0 && Number.isFinite(relativeLimit))) throw new RangeError('Invalid relative jitter limit');
  // Jitter is applied in proportion to each row's own variance, so that
  // rescaling one observation (e.g. converting a directional reading to
  // different units) rescales its regularization identically and leaves
  // every other row's share untouched.
  const scales = gram.map((row, i) => Math.abs(row[i]));
  let jitter = 0;
  for (let retry = 0; retry <= 16; retry++) {
    const factor = cholesky(gram, jitter, scales);
    if (factor !== null) return { factor, jitter, retry };
    if (relativeLimit === 0) break;
    const next = jitter === 0 ? Math.min(Number.EPSILON, relativeLimit) : Math.min(jitter * 10, relativeLimit);
    if (!(next > jitter && Number.isFinite(next))) break;
    jitter = next;
  }
  throw new RangeError('Covariance is not positive definite within diagonal jitter budget');
}
