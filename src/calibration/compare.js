// 固定拟合与留出记录、改变交接批次后的核对工具：
// 1) 身份与判定必须一致；
// 2) 区域后验、预测、得分按调用方给定的绝对/相对容差核对；
// 3) 找出相对整批参考首先偏离的读数，以及预测协方差所涉及的读数对。

function withinTolerance(actual, expected, absoluteTolerance, relativeTolerance) {
  if (!Number.isFinite(actual) || !Number.isFinite(expected)) return false;
  const difference = Math.abs(actual - expected);
  return difference <= absoluteTolerance + relativeTolerance * Math.max(1, Math.abs(expected));
}

function assertTolerance(actual, expected, label, absoluteTolerance, relativeTolerance, failures) {
  if (!withinTolerance(actual, expected, absoluteTolerance, relativeTolerance)) {
    failures.push({ path: label, actual, expected, absoluteDifference: Math.abs(actual - expected) });
  }
}

function compareVectors(actual, expected, label, absoluteTolerance, relativeTolerance, failures) {
  if (actual.length !== expected.length) {
    failures.push({ path: label, actual: actual.length, expected: expected.length, reason: 'length mismatch' });
    return;
  }
  actual.forEach((value, i) => assertTolerance(value, expected[i], `${label}[${i}]`, absoluteTolerance, relativeTolerance, failures));
}

function compareMatrices(actual, expected, label, absoluteTolerance, relativeTolerance, failures) {
  if (actual.length !== expected.length) {
    failures.push({ path: label, actual: actual.length, expected: expected.length, reason: 'row count mismatch' });
    return;
  }
  actual.forEach((row, i) => compareVectors(row, expected[i], `${label}[${i}]`, absoluteTolerance, relativeTolerance, failures));
}

function compareRegionPosterior(reference, challenger, absoluteTolerance, relativeTolerance, failures) {
  const referenceOrder = reference.joint.order;
  const challengerOrder = challenger.joint.order;
  const sameOrder =
    referenceOrder.length === challengerOrder.length &&
    referenceOrder.every((entry, i) => entry.specimen === challengerOrder[i].specimen && entry.region === challengerOrder[i].region);
  if (!sameOrder) failures.push({ path: 'regionPosterior.order', reason: 'specimen/region alignment mismatch' });
  compareVectors(reference.joint.means, challenger.joint.means, 'regionPosterior.mean', absoluteTolerance, relativeTolerance, failures);
  compareMatrices(reference.joint.covariance, challenger.joint.covariance, 'regionPosterior.covariance', absoluteTolerance, relativeTolerance, failures);
}

function compareReports(referenceReport, challengerReport, absoluteTolerance, relativeTolerance, failures) {
  const referenceIds = referenceReport.revealed.map((entry) => entry.identity);
  const challengerIds = challengerReport.revealed.map((entry) => entry.identity);
  const sameIdentity =
    referenceIds.length === challengerIds.length && referenceIds.every((identity, i) => identity === challengerIds[i]);
  if (!sameIdentity) failures.push({ path: 'revealed.identity', reference: referenceIds, challenger: challengerIds, reason: 'identity mismatch' });
  if (referenceReport.credibility.confirmed !== challengerReport.credibility.confirmed) {
    failures.push({
      path: 'credibility.confirmed',
      reference: referenceReport.credibility.confirmed,
      challenger: challengerReport.credibility.confirmed,
      reason: 'decision mismatch',
    });
  }
  for (const id of ['inherited', 'newCalibration']) {
    assertTolerance(
      referenceReport.scores[id],
      challengerReport.scores[id],
      `scores.${id}`,
      absoluteTolerance,
      relativeTolerance,
      failures,
    );
    const referenceRemaining = referenceReport.perHypothesis[id].remaining;
    const challengerRemaining = challengerReport.perHypothesis[id].remaining;
    compareVectors(referenceRemaining.mean, challengerRemaining.mean, `remaining[${id}].mean`, absoluteTolerance, relativeTolerance, failures);
    compareMatrices(
      referenceRemaining.covariance,
      challengerRemaining.covariance,
      `remaining[${id}].covariance`,
      absoluteTolerance,
      relativeTolerance,
      failures,
    );
  }
  compareVectors(
    referenceReport.mixture.mean,
    challengerReport.mixture.mean,
    'remaining[mixture].mean',
    absoluteTolerance,
    relativeTolerance,
    failures,
  );
  compareMatrices(
    referenceReport.mixture.covariance,
    challengerReport.mixture.covariance,
    'remaining[mixture].covariance',
    absoluteTolerance,
    relativeTolerance,
    failures,
  );
}

// 逐条前缀对照：找出改变分批方式后首个累计得分/预测偏离整批参考的登记读数。
function firstPrefixDeviation(referenceCase, challengerCase, absoluteTolerance, relativeTolerance) {
  const reference = referenceCase.prefixTrail();
  const challenger = challengerCase.prefixTrail();
  if (reference.order.length !== challenger.order.length || reference.order.some((id, i) => id !== challenger.order[i])) {
    throw new RangeError('Prefix trails must cover the same revealed identities in registration order');
  }
  for (let step = 0; step < reference.order.length; step++) {
    const failures = [];
    for (const id of ['inherited', 'newCalibration']) {
      assertTolerance(
        reference[id][step].cumulativeLogScore,
        challenger[id][step].cumulativeLogScore,
        `cumulativeLogScore.${id}`,
        absoluteTolerance,
        relativeTolerance,
        failures,
      );
      assertTolerance(
        reference[id][step].predictiveMean,
        challenger[id][step].predictiveMean,
        `predictiveMean.${id}`,
        absoluteTolerance,
        relativeTolerance,
        failures,
      );
      assertTolerance(
        reference[id][step].predictiveVariance,
        challenger[id][step].predictiveVariance,
        `predictiveVariance.${id}`,
        absoluteTolerance,
        relativeTolerance,
        failures,
      );
    }
    if (failures.length) {
      return {
        deviates: true,
        step,
        identity: reference.order[step],
        failures,
        reference: { inherited: reference.inherited[step], newCalibration: reference.newCalibration[step] },
        challenger: { inherited: challenger.inherited[step], newCalibration: challenger.newCalibration[step] },
      };
    }
  }
  return { deviates: false, step: null, identity: null, failures: [] };
}

// 列出某解释下剩余读数联合预测中显著相关的读数对（按登记顺序），
// 用于定位协方差所涉及的读数对。
function covariancePairs(report, hypothesis = 'mixture', floor = 0) {
  let block;
  let identities;
  if (hypothesis === 'mixture') {
    block = report.mixture.covariance;
    identities = report.mixture.identities;
  } else {
    block = report.perHypothesis[hypothesis].remaining.covariance;
    identities = report.perHypothesis[hypothesis].remaining.identities;
  }
  const pairs = [];
  for (let i = 0; i < identities.length; i++) {
    for (let j = i + 1; j < identities.length; j++) {
      if (Math.abs(block[i][j]) > floor) {
        pairs.push({ left: identities[i], right: identities[j], covariance: block[i][j] });
      }
    }
  }
  return pairs;
}

export function compareIngestionPaths(referenceCase, challengerCase, tolerance = {}) {
  const absoluteTolerance = tolerance.absolute ?? 1e-9;
  const relativeTolerance = tolerance.relative ?? 1e-9;
  if (!(absoluteTolerance >= 0 && relativeTolerance >= 0)) throw new RangeError('Tolerances must be non-negative');
  const failures = [];
  const referenceReport = referenceCase.report();
  const challengerReport = challengerCase.report();
  compareReports(referenceReport, challengerReport, absoluteTolerance, relativeTolerance, failures);
  compareRegionPosterior(referenceCase.regionPosterior(), challengerCase.regionPosterior(), absoluteTolerance, relativeTolerance, failures);
  return Object.freeze({
    consistent: failures.length === 0,
    absoluteTolerance,
    relativeTolerance,
    failures: Object.freeze(failures),
    firstPrefixDeviation: firstPrefixDeviation(referenceCase, challengerCase, absoluteTolerance, relativeTolerance),
    referenceCovariancePairs: Object.freeze(covariancePairs(referenceReport)),
    challengerCovariancePairs: Object.freeze(covariancePairs(challengerReport)),
  });
}

export { covariancePairs, withinTolerance };
