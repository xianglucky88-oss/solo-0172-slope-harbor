import { compensatedSum } from './accumulate.js';

// Streaming double integral of the kernel over two signed quadrature node sets.
//
// Nodes carry `weight = signedMultiplicity * quadratureWeight`. The routine never builds
// an n_a by n_b matrix: it keeps only one running inner accumulator, so the extra working
// memory is O(1) in the number of nodes while the arithmetic stays O(n_a * n_b).
export function streamDoubleIntegral(kernel, leftNodes, rightNodes) {
  const total = compensatedSum();
  for (const left of leftNodes) {
    const inner = compensatedSum();
    for (const right of rightNodes) {
      inner.add(right.weight * kernel(left, right));
    }
    total.add(left.weight * inner.value());
  }
  const value = total.value();
  if (!Number.isFinite(value)) throw new RangeError('Integral prior covariance exceeds numeric range');
  return value;
}

// Signed tensor nodes for one fragment: identical to tensorNodes, but every quadrature
// weight is multiplied by the fragment's net signed multiplicity.
export function signedTensorNodes(tensorNodesFor, fragment, rule) {
  const region = { lower: fragment.lower, size: fragment.size };
  const base = tensorNodesFor(region, rule);
  if (fragment.weight === 1) return base;
  return base.map((node) => ({ ...node, weight: node.weight * fragment.weight }));
}

// Concatenate several signed node sets without materialising a pairwise matrix.
export function concatNodes(nodeSets) {
  const merged = [];
  for (const set of nodeSets) for (const node of set) merged.push(node);
  return merged;
}
