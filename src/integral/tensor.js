export function tensorNodes(region, rule) {
  let nodes = [{ x: [], weight: 1, direction: null }];
  for (const [axis, size] of region.size.entries()) {
    nodes = nodes.flatMap((prefix) => rule.map(({ unit, weight }) => ({
      x: [...prefix.x, region.lower[axis] + unit * size], direction: null, weight: prefix.weight * weight * size,
    })));
  }
  if (nodes.some(({ weight }) => !(weight > 0 && Number.isFinite(weight)))) throw new RangeError('Region quadrature weights exceed numeric range');
  return nodes;
}
