import { assembleRegions } from './region-batch.js';
import { reviewPrecision } from './precision-audit.js';
import { regionContrast } from '../posterior/region-contrast.js';
import { drawRegions } from '../posterior/region-draw.js';
import { cancellationSignature } from './fragment.js';
import { MemoryAccount, systemResidency, inputResidency, outputBytes } from './memory-account.js';
import { unpackSystem } from '../model/system-handle.js';

// Merge split / reordered fragments back into net-weighted whole rectangles. Identical
// geometries accumulate their signed multiplicity and zero-net rectangles drop out, so
// the reference genuinely queries whole rectangles rather than the caller's fragments.
export function consolidateRectangles(fragments) {
  const merged = new Map();
  const regionOrder = [];
  for (const fragment of fragments) {
    if (!merged.has(fragment.regionId)) {
      merged.set(fragment.regionId, new Map());
      regionOrder.push(fragment.regionId);
    }
    const table = merged.get(fragment.regionId);
    const key = cancellationSignature(fragment);
    if (!table.has(key)) {
      table.set(key, { ...fragment, weight: 0 });
    }
    table.get(key).weight += fragment.weight;
  }
  const whole = [];
  for (const regionId of regionOrder) {
    for (const rect of merged.get(regionId).values()) {
      if (rect.weight !== 0) whole.push(rect);
    }
  }
  return whole;
}

function budgetExceeded(assembled, budget) {
  if (!Number.isFinite(budget) || budget <= 0) return false;
  return assembled.nodeCounts.some((count) => count > budget);
}

// Entry point for a batch of signed rectangular region requests on one fitted system.
//
// options:
//   orders:          { lower, higher } quadrature orders (defaults 4 and 8)
//   tolerances:      { absolute, relative } caller-supplied alignment tolerances
//   changeThreshold: { mean, covariance } low->high change gate
//   nodeBudget:      max quadrature nodes per region for the high tier
//   contrasts:       array of { id, coefficients: { regionId: weight } }
//   draws:           { count, seed }
export function regionBatch(systemInput, fragments, options = {}) {
  const system = unpackSystem(systemInput);
  const orders = { lower: options.orders?.lower ?? 4, higher: options.orders?.higher ?? 8 };
  if (!(orders.lower < orders.higher)) throw new RangeError('Higher precision order must exceed the lower order');
  const nodeBudget = options.nodeBudget ?? Infinity;

  const working = new MemoryAccount('prediction-working');

  const lower = assembleRegions(system, fragments, orders.lower, working);
  const lowerReference = assembleRegions(system, consolidateRectangles(fragments), orders.lower, new MemoryAccount('reference-working'));

  // Build the high tier only while it stays inside the precision budget. Exceeding the
  // budget leaves the tier unavailable and the audit reports precision as unconfirmed.
  let higher = null;
  let higherReference = null;
  const candidateHigh = assembleRegions(system, fragments, orders.higher, working);
  if (!budgetExceeded(candidateHigh, nodeBudget)) {
    higher = candidateHigh;
    higherReference = assembleRegions(system, consolidateRectangles(fragments), orders.higher, new MemoryAccount('reference-working'));
  }

  const audit = reviewPrecision(
    { lower, higher },
    { lower: lowerReference, higher: higherReference },
    { tolerances: options.tolerances, changeThreshold: options.changeThreshold },
  );

  const primary = higher ?? lower;
  const contrasts = (options.contrasts ?? []).map((entry) => ({
    id: entry.id,
    ...regionContrast(primary, entry.coefficients),
  }));

  let draws = null;
  if (options.draws) {
    draws = drawRegions(primary, options.draws.count, options.draws.seed);
  }

  const residency = {
    systemBytes: systemResidency(system),
    inputBytes: inputResidency(fragments, system.width),
    outputBytes: outputBytes(primary.regionIds.length, draws?.count ?? 0),
  };

  return {
    regionIds: primary.regionIds,
    order: primary.order,
    means: primary.means,
    covariance: primary.covariance,
    cancelledRegions: primary.cancelled,
    contrasts,
    draws,
    precision: audit,
    tiers: {
      lower: { order: lower.order, nodeCounts: lower.nodeCounts },
      higher: higher ? { order: higher.order, nodeCounts: higher.nodeCounts } : null,
    },
    fragmentCount: fragments.length,
    memory: {
      residency,
      working: working.snapshot(),
      scaling: 'linear in fragment count; pairwise node matrices are never retained',
    },
  };
}
