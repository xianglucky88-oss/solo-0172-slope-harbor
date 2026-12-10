import { compensatedSum } from './accumulate.js';

export function doubleIntegral(kernel, a, b) {
  const total = compensatedSum();
  for (const left of a) {
    const inner = compensatedSum();
    for (const right of b) inner.add(right.weight * kernel(left, right));
    total.add(left.weight * inner.value());
  }
  if (!Number.isFinite(total.value())) throw new RangeError('Integral prior covariance exceeds numeric range');
  return total.value();
}
