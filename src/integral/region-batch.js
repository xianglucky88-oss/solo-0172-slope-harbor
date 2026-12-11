import { groupFragments, isFullyCancelled } from './fragment.js';
import { quadratureRule } from './legendre.js';
import { tensorNodes } from './tensor.js';
import { signedTensorNodes } from './stream-integral.js';
import { streamDoubleIntegral } from './stream-integral.js';
import { projectSignedNodes, addProjection } from './signed-project.js';
import { dot } from '../matrix/dot.js';
import { MemoryAccount, nodeBytes, float64Bytes } from './memory-account.js';
import { unpackSystem } from '../model/system-handle.js';

// Assemble a batch of signed rectangular fragments into one joint posterior over the
// logical region identities.
//
// Memory design (fixed system, region count, dimension and quadrature order):
//   - fragments themselves are input residency, not prediction working memory;
//   - the mean/projection pass holds one fragment's nodes at a time -> O(order^d);
//   - the covariance pass holds two fragment node sets at a time -> O(order^d);
//   - region accumulators are O(regions * trainingRows), independent of fragment count.
// Hence peak extra working memory grows linearly (below quadratic) in the fragment count.
export function assembleRegions(systemInput, fragments, order, memory = new MemoryAccount()) {
  const system = unpackSystem(systemInput);
  const rule = quadratureRule(order);
  const { order: regionOrder, byId } = groupFragments(fragments, system.width);
  const regionCount = regionOrder.length;
  if (regionCount > 8) throw new RangeError('Expected 1–8 distinct region identities');
  const trainingRows = system.rows.length;

  const cancelled = new Set();
  const accumulators = new Map();

  // --- Pass 1: region means and whitened cross-covariance projections ---------------
  for (const regionId of regionOrder) {
    const parts = byId.get(regionId);
    const acc = {
      mean: 0,
      projection: new Float64Array(trainingRows),
      fragmentCount: parts.length,
      nodeCount: 0,
    };
    memory.allocate(float64Bytes(trainingRows));
    if (isFullyCancelled(parts)) {
      cancelled.add(regionId);
      accumulators.set(regionId, acc);
      continue;
    }
    for (const fragment of parts) {
      const nodes = signedTensorNodes(tensorNodes, fragment, rule);
      const scratch = memory.scope(nodes.length * nodeBytes(system.width));
      acc.nodeCount += nodes.length;
      const projected = projectSignedNodes(system, nodes);
      addProjection(acc, projected);
      scratch.release();
    }
    accumulators.set(regionId, acc);
  }

  // --- Pass 2: prior double integrals via streaming fragment pairs -------------------
  const prior = Array.from({ length: regionCount }, () => new Float64Array(regionCount));
  memory.allocate(float64Bytes(regionCount * regionCount));

  const integralBetween = (partsA, partsB) => {
    let value = 0;
    for (const fa of partsA) {
      const nodesA = signedTensorNodes(tensorNodes, fa, rule);
      const holdA = memory.scope(nodesA.length * nodeBytes(system.width));
      for (const fb of partsB) {
        const nodesB = signedTensorNodes(tensorNodes, fb, rule);
        const holdB = memory.scope(nodesB.length * nodeBytes(system.width));
        value += streamDoubleIntegral(system.kernel, nodesA, nodesB);
        holdB.release();
      }
      holdA.release();
    }
    return value;
  };

  for (let i = 0; i < regionCount; i += 1) {
    for (let j = 0; j <= i; j += 1) {
      const idA = regionOrder[i];
      const idB = regionOrder[j];
      let value;
      if (cancelled.has(idA) || cancelled.has(idB)) {
        value = 0;
      } else {
        value = integralBetween(byId.get(idA), byId.get(idB));
      }
      prior[j][i] = prior[i][j] = value;
    }
  }

  // --- Posterior covariance: prior double integral minus projected information -------
  const means = new Array(regionCount).fill(0);
  const covariance = Array.from({ length: regionCount }, () => new Array(regionCount).fill(0));
  for (let i = 0; i < regionCount; i += 1) {
    const idA = regionOrder[i];
    means[i] = cancelled.has(idA) ? 0 : accumulators.get(idA).mean;
    for (let j = 0; j <= i; j += 1) {
      const idB = regionOrder[j];
      let value;
      if (cancelled.has(idA) || cancelled.has(idB)) {
        value = 0;
      } else {
        const removed = dot(accumulators.get(idA).projection, accumulators.get(idB).projection);
        value = prior[i][j] - removed;
        if (!Number.isFinite(value)) throw new RangeError('Ill-conditioned regional covariance');
        if (i === j) {
          const floor = -128 * Number.EPSILON * Math.max(Math.abs(prior[i][j]), Math.abs(removed));
          if (value < floor) throw new RangeError('Ill-conditioned regional covariance');
          value = Math.max(0, value);
        }
      }
      covariance[i][j] = value;
      covariance[j][i] = value;
    }
  }

  return {
    regionIds: regionOrder,
    means,
    covariance,
    cancelled: [...cancelled],
    order,
    fragmentCount: fragments.length,
    nodeCounts: regionOrder.map((id) => accumulators.get(id).nodeCount),
    memory: memory.snapshot(),
  };
}
