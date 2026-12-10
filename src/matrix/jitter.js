import { cholesky } from './cholesky.js';

export function guardedFactor(gram, relativeLimit = 1e-8) {
  if (!(relativeLimit >= 0 && Number.isFinite(relativeLimit))) throw new RangeError('Invalid relative jitter limit');
  const scale = Math.max(0, ...gram.map((row, i) => Math.abs(row[i])));
  let jitter = 0;
  for (let retry = 0; retry <= 16; retry++) {
    const factor = cholesky(gram, jitter);
    if (factor !== null) return { factor, jitter, retry };
    if (relativeLimit === 0) break;
    const limit = scale * relativeLimit;
    const next = jitter === 0 ? Math.min(scale * Number.EPSILON, limit) : Math.min(jitter * 10, limit);
    if (!(next > jitter && Number.isFinite(next))) break;
    jitter = next;
  }
  throw new RangeError('Covariance is not positive definite within diagonal jitter budget');
}
