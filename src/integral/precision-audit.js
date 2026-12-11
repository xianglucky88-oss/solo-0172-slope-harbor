// Caller-supplied tolerance check. A value matches the reference when it lies within
// either the absolute tolerance or the relative tolerance scaled by the larger magnitude.
// Non-finite quantities (including null/undefined) never match, so a broken assembly
// cannot be hidden by a tolerance comparison.
export function withinTolerance(actual, reference, { absolute = 1e-8, relative = 1e-6 } = {}) {
  if (!Number.isFinite(actual) || !Number.isFinite(reference)) return false;
  const tol = absolute + relative * Math.max(Math.abs(actual), Math.abs(reference));
  return Math.abs(actual - reference) <= tol;
}

function defaultTolerances(tolerances = {}) {
  return {
    absolute: tolerances.absolute ?? 1e-8,
    relative: tolerances.relative ?? 1e-6,
  };
}

// Compare a candidate joint posterior against a same-tier whole-batch reference, keyed by
// stable region identity rather than array position. The first quantity that fails to
// align is reported with its precision tier and the region / region pair involved.
export function alignByRegion(candidate, reference, tolerances = {}) {
  const tol = defaultTolerances(tolerances);
  const failures = [];

  const referenceIndex = new Map(reference.regionIds.map((id, index) => [id, index]));
  for (const id of candidate.regionIds) {
    if (!referenceIndex.has(id)) {
      failures.push({ kind: 'mean', tier: candidate.order, region: id, detail: 'region missing from reference' });
    }
  }
  if (failures.length) return { aligned: false, first: failures[0], failures };

  for (let i = 0; i < candidate.regionIds.length; i += 1) {
    const id = candidate.regionIds[i];
    const ri = referenceIndex.get(id);
    if (!withinTolerance(candidate.means[i], reference.means[ri], tol)) {
      failures.push({
        kind: 'mean', tier: candidate.order, region: id,
        actual: candidate.means[i], reference: reference.means[ri],
      });
    }
  }

  for (let i = 0; i < candidate.regionIds.length && !failures.length; i += 1) {
    for (let j = 0; j <= i; j += 1) {
      const idA = candidate.regionIds[i];
      const idB = candidate.regionIds[j];
      const ri = referenceIndex.get(idA);
      const rj = referenceIndex.get(idB);
      if (!withinTolerance(candidate.covariance[i][j], reference.covariance[ri][rj], tol)) {
        failures.push({
          kind: 'covariance', tier: candidate.order, pair: [idA, idB],
          actual: candidate.covariance[i][j], reference: reference.covariance[ri][rj],
        });
        break;
      }
    }
  }

  return { aligned: failures.length === 0, first: failures[0] ?? null, failures };
}

// A shift from the coarse to the fine precision tier is flagged separately. A quantity
// whose mean is stable can still be flagged here when its covariance moves beyond the
// caller's change threshold, so convergence problems are not hidden by stable means.
export function tierShifts(lower, higher, changeThreshold = {}) {
  const threshold = {
    mean: changeThreshold.mean ?? 1e-6,
    covariance: changeThreshold.covariance ?? 1e-6,
  };
  const index = new Map(lower.regionIds.map((id, i) => [id, i]));
  const flagged = [];
  for (let i = 0; i < higher.regionIds.length; i += 1) {
    const id = higher.regionIds[i];
    const li = index.get(id);
    const meanDelta = higher.means[i] - lower.means[li];
    if (Math.abs(meanDelta) > threshold.mean) {
      flagged.push({ kind: 'mean', region: id, delta: meanDelta, threshold: threshold.mean });
    }
  }
  for (let i = 0; i < higher.regionIds.length; i += 1) {
    for (let j = 0; j <= i; j += 1) {
      const idA = higher.regionIds[i];
      const idB = higher.regionIds[j];
      const li = index.get(idA);
      const lj = index.get(idB);
      const covDelta = higher.covariance[i][j] - lower.covariance[li][lj];
      if (Math.abs(covDelta) > threshold.covariance) {
        flagged.push({ kind: 'covariance', pair: [idA, idB], delta: covDelta, threshold: threshold.covariance });
      }
    }
  }
  return flagged;
}

// Full two-tier precision review.
//
// tiers: { lower: assembled, higher: assembled | null }
// references: { lower: wholeBatch, higher: wholeBatch | null }
//
// When the high tier could not be produced inside the precision budget it arrives as
// null and the result is explicitly `precisionConfirmed: false` with reason
// 'high-tier-unavailable', rather than silently trusting the coarse tier.
export function reviewPrecision(tiers, references, options = {}) {
  const tolerances = defaultTolerances(options.tolerances);
  const lowerAlignment = alignByRegion(tiers.lower, references.lower, tolerances);
  const report = {
    precisionConfirmed: false,
    lower: { order: tiers.lower.order, aligned: lowerAlignment.aligned, firstMismatch: lowerAlignment.first },
    higher: null,
    shiftFlags: [],
    reason: null,
  };

  if (!lowerAlignment.aligned) {
    report.reason = 'lower-tier-mismatch';
    return report;
  }
  if (!tiers.higher || !references.higher) {
    report.reason = 'high-tier-unavailable';
    return report;
  }

  const higherAlignment = alignByRegion(tiers.higher, references.higher, tolerances);
  report.higher = { order: tiers.higher.order, aligned: higherAlignment.aligned, firstMismatch: higherAlignment.first };
  if (!higherAlignment.aligned) {
    report.reason = 'higher-tier-mismatch';
    return report;
  }

  report.shiftFlags = tierShifts(tiers.lower, tiers.higher, options.changeThreshold);
  if (report.shiftFlags.length) {
    report.reason = 'tier-shift-exceeds-threshold';
    return report;
  }

  report.precisionConfirmed = true;
  report.reason = 'confirmed';
  return report;
}
