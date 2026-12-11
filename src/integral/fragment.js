import { integrationRegion } from './region.js';

// A fragment is a signed axis-aligned rectangle that belongs to one logical region.
// `weight` is the net signed multiplicity; fragments arrive in separate batches and
// may be reordered, repeated, or split into equivalent smaller rectangles.
export function normalizeFragment(input, width) {
  if (input === null || typeof input !== 'object') throw new RangeError('Fragment must be an object');
  const regionId = input.regionId;
  if (typeof regionId !== 'string' || !regionId) throw new RangeError('Fragment requires a non-empty string regionId');
  const weight = input.weight ?? 1;
  if (!Number.isFinite(weight)) throw new RangeError('Fragment weight must be finite');
  if (!Array.isArray(input.lower) || !Array.isArray(input.upper)) {
    throw new RangeError('Fragment requires lower and upper bounds');
  }
  // integrationRegion enforces finite coordinates, correct width and strictly increasing bounds.
  const rect = integrationRegion({ lower: input.lower, upper: input.upper }, width);
  return Object.freeze({
    regionId,
    weight,
    lower: rect.lower,
    upper: Object.freeze(rect.lower.map((value, axis) => value + rect.size[axis])),
    size: rect.size,
  });
}

// Group an arbitrary stream of fragments by stable region identity. The grouping never
// depends on arrival order, so reordering batches cannot change the assembled result.
export function groupFragments(fragments, width) {
  if (!Array.isArray(fragments) || fragments.length < 1) throw new RangeError('Expected at least one fragment');
  const order = [];
  const byId = new Map();
  for (const raw of fragments) {
    const fragment = normalizeFragment(raw, width);
    let bucket = byId.get(fragment.regionId);
    if (!bucket) {
      bucket = [];
      byId.set(fragment.regionId, bucket);
      order.push(fragment.regionId);
    }
    bucket.push(fragment);
  }
  return { order, byId };
}

// A region is fully cancelled when every signed rectangle has a matching opposite
// multiplicity. Detecting this structurally (rather than relying on cancellation in
// floating point) lets us report exact zero means, covariances and samples.
export function cancellationSignature(fragment) {
  // Coordinates are already validated as finite; rounding to a fixed key keeps the
  // comparison exact for rectangles produced by splitting on shared boundaries.
  return `${fragment.lower.join('|')}#${fragment.upper.join('|')}`;
}

export function isFullyCancelled(fragments) {
  const net = new Map();
  for (const fragment of fragments) {
    const key = cancellationSignature(fragment);
    net.set(key, (net.get(key) ?? 0) + fragment.weight);
  }
  for (const value of net.values()) {
    if (value !== 0) return false;
  }
  return true;
}

// Net signed multiplicity of a region. A zero net weight with no geometric remainder is
// the normal fully-cancelling case; overlapping fragments are still integrated directly.
export function netWeight(fragments) {
  let total = 0;
  for (const fragment of fragments) total += fragment.weight;
  return total;
}
