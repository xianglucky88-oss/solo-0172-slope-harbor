import { compensatedSum } from './accumulate.js';
import { dot } from '../matrix/dot.js';
import { forwardSolve } from '../matrix/forward.js';

export function projectRegion(system, nodes) {
  const mean = compensatedSum();
  for (const node of nodes) mean.add(node.weight * system.mean(node));
  const cross = system.rows.map((observation) => {
    const total = compensatedSum();
    for (const node of nodes) total.add(node.weight * system.kernel(observation, node));
    return total.value();
  });
  const conditionalMean = mean.value() + dot(cross, system.alpha);
  if (!Number.isFinite(conditionalMean)) throw new RangeError('Integral mean exceeds numeric range');
  return { mean: conditionalMean, projection: forwardSolve(system.factor, cross) };
}
