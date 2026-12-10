import { forwardSolve } from './forward.js';
import { dot } from './dot.js';

export function inverseDiagonal(lower) {
  return lower.map((_, column) => {
    const whitened = forwardSolve(lower, lower.map((_, i) => Number(i === column)));
    return dot(whitened, whitened);
  });
}
