import { forwardSolve } from '../matrix/forward.js';
import { dot } from '../matrix/dot.js';

export function crossProjection(system, query) {
  const cross = system.rows.map((observed) => system.kernel(observed, query));
  return { mean: system.mean(query) + dot(cross, system.alpha), projected: forwardSolve(system.factor, cross) };
}
