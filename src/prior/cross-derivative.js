import { dot } from '../matrix/dot.js';

export function derivativeFactor(a, b, projected, precision) {
  const left = a === null ? 0 : dot(a, projected);
  const right = b === null ? 0 : dot(b, projected);
  if (a === null && b === null) return 1;
  if (a === null) return right;
  if (b === null) return -left;
  const aligned = a.reduce((sum, v, i) => sum + v * precision[i] * b[i], 0);
  return aligned - left * right;
}
