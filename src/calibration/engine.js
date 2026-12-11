// 校准归属引擎：管理留出批的分批/乱序揭晓，按两种解释给出
// 联合对数得分、分差、可信度、其余读数联合预测、逐条前缀与触发建议。
//
// 固定拟合记录与留出登记后，任何揭晓路径（分批、乱序）对同一已揭晓集合
// 都得到相同的报告；差异仅体现在前缀轨迹上。

import { buildStudy, validateHoldout } from './records.js';
import { fitStudyPosterior, holdoutJoint, projectRegions } from './hypotheses.js';
import {
  conditionGaussian,
  observedLogDensity,
  quadraticInequalityIntervals,
  sequentialScores,
} from './linear-gaussian.js';
import { intervalProbability, logSumExp } from './math-gaussian.js';

const HYPOTHESES = Object.freeze(['inherited', 'newCalibration']);

function normalizePriors(priors) {
  if (!priors || typeof priors !== 'object') throw new RangeError('Prior probabilities for the two interpretations are required');
  const values = HYPOTHESES.map((id) => {
    if (!Number.isFinite(priors[id]) || priors[id] < 0) throw new RangeError(`Prior for ${id} must be finite and non-negative`);
    return priors[id];
  });
  const total = values[0] + values[1];
  if (!(total > 0)) throw new RangeError('At least one prior probability must be positive');
  return Object.freeze({ inherited: values[0] / total, newCalibration: values[1] / total });
}

export function createCalibrationCase(config) {
  if (!config || typeof config !== 'object') throw new RangeError('Calibration case configuration required');
  const study = buildStudy(config.study);
  const holdout = validateHoldout(study, config.holdout, { requireCalibrationBatch: true });
  const priors = normalizePriors(config.priors);
  const threshold = config.threshold ?? 0.95;
  if (!(threshold > 0.5 && threshold <= 1)) throw new RangeError('Confirmation threshold must satisfy 0.5 < threshold <= 1');
  const newCalibrationVariance = config.newCalibrationVariance;
  const jitterLimit = config.jitterLimit ?? 1e-10;
  if (!(Number.isFinite(newCalibrationVariance) && newCalibrationVariance >= 0)) {
    throw new RangeError('Known variance for a fresh calibration offset is required');
  }

  const posterior = fitStudyPosterior(study, jitterLimit);
  const regionPosterior = projectRegions(study, posterior);
  const joints = Object.freeze({
    inherited: holdoutJoint(study, posterior, holdout, { inherited: true, newCalibrationVariance }),
    newCalibration: holdoutJoint(study, posterior, holdout, { inherited: false, newCalibrationVariance }),
  });
  const indexById = new Map(holdout.map((row, index) => [row.id, index]));
  const registrationOrder = holdout.map((row, index) => index);

  // 已揭晓状态：identity -> 最新有效回传；冲突单独登记。
  const revealed = new Map();
  const conflicts = [];
  const ingestLog = [];
  const publishedVersions = new Map();
  let sequence = 0;

  function ingest(entries, source = 'caller') {
    if (!Array.isArray(entries)) throw new RangeError('Revelations must be an array of reports');
    const accepted = [];
    for (const entry of entries) {
      if (!entry || typeof entry.id !== 'string' || !indexById.has(entry.id)) {
        throw new RangeError(`Unknown holdout reading identity: ${entry?.id}`);
      }
      if (!Number.isFinite(entry.y)) throw new RangeError(`Revelation for ${entry.id} needs a finite value`);
      const index = indexById.get(entry.id);
      const identity = holdout[index].id;
      const current = revealed.get(identity);
      if (current !== undefined) {
        if (Object.is(current.y, entry.y) || current.y === entry.y) {
          // 同一读数相同回传只计一次。
          ingestLog.push(Object.freeze({ identity, source, status: 'duplicate-ignored', y: entry.y }));
          continue;
        }
        // 冲突回传：指出来源，保留上次有效报告。
        conflicts.push(Object.freeze({
          identity,
          rejectedSource: source,
          rejectedValue: entry.y,
          retainedSource: current.source,
          retainedValue: current.y,
        }));
        ingestLog.push(Object.freeze({ identity, source, status: 'conflict-rejected', y: entry.y, retained: current.y }));
        continue;
      }
      const record = Object.freeze({ index, identity, y: entry.y, source, stamp: sequence++ });
      revealed.set(identity, record);
      accepted.push(record);
      ingestLog.push(Object.freeze({ identity, source, status: 'accepted', y: entry.y }));
    }
    return accepted;
  }

  function revealedIndicesInRegistration() {
    return [...revealed.values()].map((record) => record.index).sort((a, b) => holdout[a].order - holdout[b].order);
  }

  function valuesFor(indices) {
    return indices.map((index) => revealed.get(holdout[index].id).y);
  }

  function credibilityFromScores(scores) {
    const unnormalized = HYPOTHESES.map((id) => Math.log(priors[id]) + scores[id]);
    const normalizer = logSumExp(unnormalized);
    const weights = unnormalized.map((value) => Math.exp(value - normalizer));
    const result = { inherited: weights[0], newCalibration: weights[1] };
    result.confirmed = null;
    if (result.inherited > threshold) result.confirmed = 'inherited';
    else if (result.newCalibration > threshold) result.confirmed = 'newCalibration';
    return Object.freeze(result);
  }

  function hypothesisReport(id, revealedIndices, values) {
    const gaussian = joints[id];
    const remaining = registrationOrder.filter((index) => !revealedIndices.includes(index));
    const density = observedLogDensity(gaussian, revealedIndices, values, jitterLimit);
    const prediction = conditionGaussian(gaussian, revealedIndices, values, remaining, jitterLimit);
    return Object.freeze({
      hypothesis: id,
      jointLogScore: density.logDensity,
      remaining: Object.freeze({
        identities: remaining.map((index) => holdout[index].id),
        order: remaining.map((index) => holdout[index].order),
        mean: Object.freeze(prediction.mean),
        covariance: Object.freeze(prediction.covariance.map((row) => Object.freeze(row.slice()))),
      }),
    });
  }

  // 混合预测：按当前可信度对两种解释做贝叶斯模型平均。
  function mixturePrediction(credibility, perHypothesis) {
    const remaining = perHypothesis.inherited.remaining.identities.map((identity) => identity);
    const count = remaining.length;
    const means = Array(count).fill(0);
    const covariance = Array.from({ length: count }, () => new Float64Array(count));
    HYPOTHESES.forEach((id) => {
      const weight = credibility[id];
      const report = perHypothesis[id].remaining;
      for (let i = 0; i < count; i++) {
        means[i] += weight * report.mean[i];
        for (let j = 0; j < count; j++) covariance[i][j] += weight * report.covariance[i][j];
      }
    });
    // 加入模型间均值差异项：E Var + Var E。
    for (let i = 0; i < count; i++) {
      for (let j = 0; j < count; j++) {
        let spread = 0;
        const weightedMean = means[i];
        for (const id of HYPOTHESES) {
          const report = perHypothesis[id].remaining;
          spread += credibility[id] * (report.mean[i] - weightedMean) * (report.mean[j] - weightedMean);
        }
        covariance[i][j] += spread;
      }
    }
    return Object.freeze({
      identities: Object.freeze(remaining),
      mean: Object.freeze(means),
      covariance: Object.freeze(Array.from(covariance, (row) => Object.freeze(Array.from(row)))),
    });
  }

  function buildReport() {
    const revealedIndices = revealedIndicesInRegistration();
    const values = valuesFor(revealedIndices);
    const perHypothesis = {};
    for (const id of HYPOTHESES) perHypothesis[id] = hypothesisReport(id, revealedIndices, values);
    const scores = Object.freeze({
      inherited: perHypothesis.inherited.jointLogScore,
      newCalibration: perHypothesis.newCalibration.jointLogScore,
    });
    const credibility = credibilityFromScores(scores);
    return Object.freeze({
      revealed: Object.freeze(revealedIndices.map((index) => Object.freeze({
        identity: holdout[index].id,
        order: holdout[index].order,
        y: revealed.get(holdout[index].id).y,
        source: revealed.get(holdout[index].id).source,
      }))),
      scores,
      scoreDifference: Object.freeze({
        minus: 'inherited - newCalibration',
        value: scores.inherited - scores.newCalibration,
      }),
      credibility,
      perHypothesis: Object.freeze(perHypothesis),
      mixture: mixturePrediction(credibility, perHypothesis),
      conflicts: Object.freeze(conflicts.slice()),
    });
  }

  // 按登记顺序逐条纳入的前缀轨迹：每步的预测、单步与累计得分、当时可信度。
  function prefixTrail() {
    const ordered = revealedIndicesInRegistration();
    const values = valuesFor(ordered);
    const trails = {};
    for (const id of HYPOTHESES) {
      const steps = sequentialScores(joints[id], ordered, values, jitterLimit);
      let cumulative = 0;
      trails[id] = steps.map((step) => {
        cumulative = step.cumulative;
        return Object.freeze({
          identity: holdout[step.index].id,
          order: holdout[step.index].order,
          predictiveMean: step.mean,
          predictiveVariance: step.variance,
          residual: step.residual,
          stepLogScore: step.logScore,
          cumulativeLogScore: cumulative,
        });
      });
    }
    // 每一步纳入后的可信度轨迹。
    const credibilityTrail = ordered.map((_, step) => {
      const partialScores = {
        inherited: trails.inherited[step].cumulativeLogScore,
        newCalibration: trails.newCalibration[step].cumulativeLogScore,
      };
      return Object.freeze({ step, credibility: credibilityFromScores(partialScores) });
    });
    return Object.freeze({
      order: Object.freeze(ordered.map((index) => holdout[index].id)),
      inherited: Object.freeze(trails.inherited),
      newCalibration: Object.freeze(trails.newCalibration),
      credibilityTrail: Object.freeze(credibilityTrail),
    });
  }

  // 触发分析：对每个尚未揭晓读数，计算单独揭晓后任一解释越过门槛的概率。
  // 预测分布是按当前可信度混合的高斯；后验对数胜率为 y 的二次函数。
  function triggerCandidates() {
    const current = buildReport();
    if (current.credibility.confirmed !== null) return Object.freeze({ status: 'confirmed', candidates: [] });
    const revealedIndices = revealedIndicesInRegistration();
    const values = valuesFor(revealedIndices);
    const remaining = registrationOrder.filter((index) => !revealedIndices.includes(index));
    if (!remaining.length) return Object.freeze({ status: 'undecided-exhausted', candidates: [] });

    const conditional = {};
    for (const id of HYPOTHESES) {
      conditional[id] = conditionGaussian(joints[id], revealedIndices, values, remaining, jitterLimit);
    }
    const candidates = remaining.map((index) => {
      const position = remaining.indexOf(index);
      // 混合预测分布的分量。
      const components = HYPOTHESES.map((id) => ({
        id,
        weight: current.credibility[id],
        mean: conditional[id].mean[position],
        variance: conditional[id].covariance[position][position],
      }));
      // 以 y 为变量的对数胜率增量：Δℓ(y) = log p(y|H0)-log p(y|H1)（基于各解释的一元预测）。
      // log p(y|h) = -0.5[log(2π v_h) + (y-m_h)^2/v_h]。
      const m0 = components[0].mean;
      const v0 = components[0].variance;
      const m1 = components[1].mean;
      const v1 = components[1].variance;
      const a = -0.5 * (1 / v0 - 1 / v1);
      const b = m0 / v0 - m1 / v1;
      const c = -0.5 * (Math.log(v0 / v1) + (m0 * m0) / v0 - (m1 * m1) / v1);
      const logit = (probability) => Math.log(probability / (1 - probability));
      // 当前已揭晓集合给出的后验对数胜率 λ_cur = logit(w0/w1)。
      const currentLogOdds = logit(current.credibility.inherited);
      // 再揭晓 y 后的后验对数胜率为 λ_cur + D(y)，其中 D(y)=a y^2+b y+c。
      // 确认 H0：λ_cur + D(y) >= +logit(t)，即 a y^2+b y+(c - (logit(t)-λ_cur)) >= 0；
      // 确认 H1：λ_cur + D(y) <= -logit(t)，即 a y^2+b y+(c + (logit(t)+λ_cur)) <= 0。
      const h0Constant = c - (logit(threshold) - currentLogOdds);
      const h1Constant = c + (logit(threshold) + currentLogOdds);
      const h0Set = quadraticInequalityIntervals(a, b, h0Constant, 1e-12, 'ge');
      const h1Set = quadraticInequalityIntervals(a, b, h1Constant, 1e-12, 'le');
      const probabilityUnder = (set) => {
        if (set.always) return 1;
        let probability = 0;
        for (const component of components) {
          for (const [lower, upper] of set.intervals) {
            probability += component.weight * intervalProbability(component.mean, component.variance, lower, upper);
          }
        }
        return Math.max(0, Math.min(1, probability));
      };
      const chanceH0 = probabilityUnder(h0Set);
      const chanceH1 = probabilityUnder(h1Set);
      return Object.freeze({
        identity: holdout[index].id,
        order: holdout[index].order,
        mixtureMean: components.reduce((sum, item) => sum + item.weight * item.mean, 0),
        mixtureVariance: mixtureMarginalVariance(components, conditional, position),
        confirmInheritedProbability: chanceH0,
        confirmNewCalibrationProbability: chanceH1,
        bestChance: Math.max(chanceH0, chanceH1),
        wouldConfirm: chanceH0 >= chanceH1 && chanceH0 > 0 ? 'inherited' : chanceH1 > 0 ? 'newCalibration' : null,
      });
    });
    const best = Math.max(0, ...candidates.map((candidate) => candidate.bestChance));
    const ranked = candidates
      .filter((candidate) => candidate.bestChance === best && best > 0)
      .sort((x, y) => x.order - y.order);
    return Object.freeze({
      status: ranked.length ? 'candidate' : 'undecided',
      threshold,
      candidates: Object.freeze(candidates),
      recommendation: ranked.length ? Object.freeze({ ...ranked[0] }) : null,
    });
  }

  function mixtureMarginalVariance(components, conditional, position) {
    const mixtureMean = components.reduce((sum, item) => sum + item.weight * item.mean, 0);
    let variance = 0;
    for (const component of components) {
      variance += component.weight * (component.variance + (component.mean - mixtureMean) ** 2);
    }
    return variance;
  }

  // 固化一个不可变发布版本：之后即使继续揭晓/确认，也能取回当时的区域后验与预测。
  function publish(label) {
    if (label !== undefined && (typeof label !== 'string' || !label)) throw new RangeError('Version label must be a non-empty string');
    const versionLabel = label ?? `v${publishedVersions.size + 1}`;
    if (publishedVersions.has(versionLabel)) throw new RangeError(`Published version label already exists: ${versionLabel}`);
    const snapshot = Object.freeze({
      label: versionLabel,
      report: buildReport(),
      prefixTrail: prefixTrail(),
      regionPosterior: freezeRegionPosterior(regionPosterior),
      priors: { ...priors },
      threshold,
    });
    publishedVersions.set(versionLabel, snapshot);
    return versionLabel;
  }

  function freezeRegionPosterior(regions) {
    return Object.freeze({
      joint: regions.joint,
      bySpecimen: Object.freeze(new Map([...regions.bySpecimen.entries()].map(([key, value]) => [key, Object.freeze(value.slice())]))),
      calibration: regions.calibration,
    });
  }

  return Object.freeze({
    study,
    holdout,
    priors,
    threshold,
    regionPosterior: () => freezeRegionPosterior(regionPosterior),
    ingest,
    conflicts: () => Object.freeze(conflicts.slice()),
    ingestLog: () => Object.freeze(ingestLog.slice()),
    report: buildReport,
    prefixTrail,
    triggerCandidates,
    publish,
    publishedVersion: (label) => {
      const snapshot = publishedVersions.get(label);
      if (!snapshot) throw new RangeError(`Unknown published version: ${label}`);
      return snapshot;
    },
    publishedLabels: () => Object.freeze([...publishedVersions.keys()]),
  });
}
