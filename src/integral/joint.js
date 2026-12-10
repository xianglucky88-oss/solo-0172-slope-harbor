import { integrationRegion } from './region.js';
import { quadratureRule } from './legendre.js';
import { tensorNodes } from './tensor.js';
import { projectRegion } from './project.js';
import { doubleIntegral } from './prior-double.js';
import { symmetric } from '../matrix/symmetric.js';
import { dot } from '../matrix/dot.js';

export function jointIntegrals(system, regions, order) {
  if (!Array.isArray(regions) || !regions.length || regions.length > 8) throw new RangeError('Expected 1–8 regions');
  const rule = quadratureRule(order);
  const nodes = regions.map((region) => tensorNodes(integrationRegion(region, system.width), rule));
  const projected = nodes.map((points) => projectRegion(system, points));
  const covariance = symmetric(nodes.length, (i, j) => {
    const prior = doubleIntegral(system.kernel, nodes[i], nodes[j]);
    const removed = dot(projected[i].projection, projected[j].projection);
    const value = prior - removed;
    if (!Number.isFinite(value) || (i === j && value < -128 * Number.EPSILON * Math.max(Math.abs(prior), Math.abs(removed)))) {
      throw new RangeError('Ill-conditioned regional covariance');
    }
    return i === j ? Math.max(0, value) : value;
  });
  return { means: projected.map(({ mean }) => mean), covariance: covariance.map((row) => [...row]), evaluationsPerRegion: rule.length ** system.width, order };
}
