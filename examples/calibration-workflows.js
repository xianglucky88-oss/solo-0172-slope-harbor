// 校准归属工作流演示与自检：
//   npm run demo -- calibration      合成数据全流程
//   npm run demo -- batching         分批/乱序揭晓与整批参考一致性
//   npm run demo -- trigger          未确认时的触发候选
//   npm run demo -- conflicts        相同回传去重与冲突保留
//   npm run demo -- versions         发布版本固化与确认后回溯
import assert from 'node:assert/strict';
import {
  createCalibrationCase,
  compareIngestionPaths,
  covariancePairs,
  gaussianLogDensity,
} from '../src/index.js';

function close(actual, expected, tolerance = 1e-8, label = '') {
  assert.ok(Number.isFinite(actual), `${label} must be finite`);
  assert.ok(Math.abs(actual - expected) <= tolerance, `${label}: ${actual} not within ${tolerance} of ${expected}`);
}

// 两个试样、各两个区域；两个校准批。留出读数登记了身份与登记顺序。
function baseConfig() {
  return {
    newCalibrationVariance: 0.36,
    threshold: 0.9,
    priors: { inherited: 0.7, newCalibration: 0.3 },
    study: {
      calibrationBatches: { B1: 0.25, B2: 0.4 },
      specimens: [
        {
          id: 'S1',
          regions: [
            { id: 'north', mean: 10, variance: 2 },
            { id: 'south', mean: 8, variance: 1.5 },
          ],
        },
        {
          id: 'S2',
          regions: [
            { id: 'north', mean: 12, variance: 2.5 },
            { id: 'south', mean: 6, variance: 1 },
          ],
        },
      ],
      readings: [
        { id: 'f1', specimen: 'S1', region: 'north', calibrationBatch: 'B1', coefficient: 1, noiseVariance: 0.1, y: 10.4 },
        { id: 'f2', specimen: 'S1', region: 'south', calibrationBatch: 'B1', coefficient: 1, noiseVariance: 0.12, y: 7.8 },
        { id: 'f3', specimen: 'S2', region: 'north', calibrationBatch: 'B2', coefficient: -1, noiseVariance: 0.08, y: 12.3 },
        { id: 'f4', specimen: 'S2', region: 'south', calibrationBatch: 'B2', coefficient: 2, noiseVariance: 0.15, y: 5.7 },
      ],
    },
    holdout: [
      { id: 'h0', order: 0, specimen: 'S1', region: 'north', calibrationBatch: 'B1', coefficient: 1, noiseVariance: 0.1 },
      { id: 'h1', order: 1, specimen: 'S1', region: 'south', calibrationBatch: 'B1', coefficient: 1, noiseVariance: 0.1 },
      { id: 'h2', order: 2, specimen: 'S2', region: 'north', calibrationBatch: 'B2', coefficient: -1, noiseVariance: 0.1 },
      { id: 'h3', order: 3, specimen: 'S2', region: 'south', calibrationBatch: 'B2', coefficient: 2, noiseVariance: 0.1 },
    ],
  };
}

function freshCase() {
  return createCalibrationCase(baseConfig());
}

// 与“沿用校准”一致的合成揭晓值：区域后验均值 + 有符号系数 * 校准批后验偏移。
// 同批读数按各自系数联动，跨批保持独立偏移，证据因此支持 inherited 解释。
const inheritedValues = [
  { id: 'h0', y: 10.381578947368421 },
  { id: 'h1', y: 7.815789473684211 },
  { id: 'h2', y: 12.293805426869623 },
  { id: 'h3', y: 5.7129847782925225 },
];

const workflows = {
  calibration() {
    const testCase = freshCase();
    // 区域联合后验按试样/区域对齐，并带跨试样、跨区域协方差。
    const regions = testCase.regionPosterior();
    assert.deepEqual(
      regions.joint.order.map((entry) => `${entry.specimen}/${entry.region}`),
      ['S1/north', 'S1/south', 'S2/north', 'S2/south'],
    );
    assert.equal(regions.joint.covariance.length, 4);
    assert.equal(regions.calibration.length, 2);
    regions.joint.means.forEach((mean) => assert.ok(Number.isFinite(mean)));

    testCase.ingest(inheritedValues.slice(0, 2), 'batch-A');
    const partial = testCase.report();
    assert.equal(partial.revealed.length, 2);
    for (const id of ['inherited', 'newCalibration']) {
      assert.ok(Number.isFinite(partial.scores[id]));
      assert.equal(partial.perHypothesis[id].remaining.identities.length, 2);
      assert.equal(partial.perHypothesis[id].remaining.covariance.length, 2);
    }
    close(partial.credibility.inherited + partial.credibility.newCalibration, 1, 1e-12, 'credibility sums to one');
    assert.ok(partial.credibility.inherited > 0.5);

    // 分差定义与得分一致。
    close(
      partial.scoreDifference.value,
      partial.scores.inherited - partial.scores.newCalibration,
      1e-12,
      'score difference',
    );

    // 前缀轨迹：每步预测、单步/累计得分，累计末值等于整集合联合得分。
    testCase.ingest(inheritedValues.slice(2), 'batch-B');
    const full = testCase.report();
    const trail = testCase.prefixTrail();
    assert.deepEqual(trail.order, ['h0', 'h1', 'h2', 'h3']);
    close(trail.inherited.at(-1).cumulativeLogScore, full.scores.inherited, 1e-9, 'inherited trail total');
    close(trail.newCalibration.at(-1).cumulativeLogScore, full.scores.newCalibration, 1e-9, 'new trail total');
    // 单步得分之和等于联合密度（高斯条件化链式法则）。
    const chained = trail.inherited.reduce((sum, step) => sum + step.stepLogScore, 0);
    close(chained, full.scores.inherited, 1e-9, 'chain rule log score');
    // 每步单步密度与显式高斯密度公式一致。
    for (const step of trail.inherited) {
      const direct = gaussianLogDensity(
        inheritedValues.find((entry) => entry.id === step.identity).y,
        step.predictiveMean,
        step.predictiveVariance,
      );
      close(direct, step.stepLogScore, 1e-10, 'explicit step density');
    }
    // 混合预测维度与剩余读数一致。
    assert.equal(full.mixture.identities.length, 0);
    return {
      regionMeans: regions.joint.means,
      scores: full.scores,
      scoreDifference: full.scoreDifference.value,
      credibility: full.credibility,
      confirmed: full.credibility.confirmed,
      trailSteps: trail.inherited.length,
    };
  },

  batching() {
    // 整批参考：一次揭晓全部。
    const reference = freshCase();
    reference.ingest(inheritedValues, 'whole-batch');

    // 挑战者：乱序、分三批交接。
    const challenger = freshCase();
    challenger.ingest([inheritedValues[2]], 'handover-1');
    challenger.ingest([inheritedValues[0], inheritedValues[3]], 'handover-2');
    challenger.ingest([inheritedValues[1]], 'handover-3');

    const result = compareIngestionPaths(reference, challenger, { absolute: 1e-9, relative: 1e-9 });
    assert.equal(result.consistent, true, `path mismatch: ${JSON.stringify(result.failures)}`);
    assert.equal(result.firstPrefixDeviation.deviates, false);

    // 身份与判定一致。
    assert.deepEqual(
      reference.report().revealed.map((entry) => entry.identity).sort(),
      challenger.report().revealed.map((entry) => entry.identity).sort(),
    );
    assert.equal(reference.report().credibility.confirmed, challenger.report().credibility.confirmed);

    // 协方差读数对：H0 下仅同一校准批的读数相关（h2/h3 同属 B2），跨批为零；
    // H1 下全批共用一个新偏移，跨批读数对也带协方差。
    const partial = freshCase();
    partial.ingest([inheritedValues[0]], 'seed');
    const partialReport = partial.report();
    const inheritedPairs = covariancePairs(partialReport, 'inherited', 1e-12);
    const newCalPairs = covariancePairs(partialReport, 'newCalibration', 1e-12);
    const pairKey = (pair) => `${pair.left}|${pair.right}`;
    const inheritedKeys = new Set(inheritedPairs.map(pairKey));
    const newCalKeys = new Set(newCalPairs.map(pairKey));
    assert.ok(inheritedKeys.has('h2|h3'), 'same-batch readings must co-vary under inherited calibration');
    assert.ok(!inheritedKeys.has('h1|h2'), 'different calibration batches are independent offsets under H0');
    assert.ok(newCalKeys.has('h1|h2'), 'a shared fresh offset induces cross-batch covariance under H1');
    return {
      consistent: result.consistent,
      tolerance: { absolute: result.absoluteTolerance, relative: result.relativeTolerance },
      inheritedPairCount: inheritedPairs.length,
      newCalibrationPairCount: newCalPairs.length,
      firstPrefixDeviation: result.firstPrefixDeviation,
    };
  },

  trigger() {
    const testCase = freshCase();
    // 只揭晓一条，保持未确认，检查触发候选按登记顺序并列规则。
    testCase.ingest([inheritedValues[0]], 'seed');
    const before = testCase.report();
    assert.equal(before.credibility.confirmed, null);
    const trigger = testCase.triggerCandidates();
    assert.ok(['undecided', 'candidate'].includes(trigger.status));
    assert.equal(trigger.candidates.length, 3);
    // 登记顺序严格递增。
    trigger.candidates.slice(1).forEach((candidate, i) => {
      assert.ok(candidate.order > trigger.candidates[i].order);
    });
    if (trigger.status === 'candidate') {
      const maximum = Math.max(...trigger.candidates.map((candidate) => candidate.bestChance));
      close(trigger.recommendation.bestChance, maximum, 1e-12, 'recommendation maximizes chance');
      const tied = trigger.candidates.filter((candidate) => Math.abs(candidate.bestChance - maximum) <= 1e-12);
      close(trigger.recommendation.order, Math.min(...tied.map((candidate) => candidate.order)), 0, 'tie uses registration order');
    }
    // 概率合法。
    for (const candidate of trigger.candidates) {
      for (const key of ['confirmInheritedProbability', 'confirmNewCalibrationProbability']) {
        assert.ok(candidate[key] >= 0 && candidate[key] <= 1);
      }
    }
    // 全部揭晓且确认后，触发分析返回 confirmed。
    inheritedValues.slice(1).forEach((entry) => testCase.ingest([entry], 'rest'));
    const after = testCase.triggerCandidates();
    assert.equal(after.status, 'confirmed');
    return { status: trigger.status, recommendation: trigger.recommendation, final: after.status };
  },

  conflicts() {
    const testCase = freshCase();
    testCase.ingest([{ id: 'h0', y: 10.5 }], 'lab-terminal-1');
    // 相同回传只计一次。
    testCase.ingest([{ id: 'h0', y: 10.5 }], 'lab-terminal-2');
    assert.equal(testCase.report().revealed.length, 1);
    // 冲突回传被拒绝并指出来源，保留上次有效报告。
    testCase.ingest([{ id: 'h0', y: 99.9 }], 'lab-terminal-3');
    const conflicts = testCase.conflicts();
    assert.equal(conflicts.length, 1);
    assert.equal(conflicts[0].identity, 'h0');
    assert.equal(conflicts[0].rejectedSource, 'lab-terminal-3');
    assert.equal(conflicts[0].retainedSource, 'lab-terminal-1');
    assert.equal(testCase.report().revealed[0].y, 10.5);
    // 未知身份拒绝。
    assert.throws(() => testCase.ingest([{ id: 'ghost', y: 1 }], 'x'), RangeError);
    return {
      revealed: testCase.report().revealed.length,
      conflicts,
      log: testCase.ingestLog().map((entry) => entry.status),
    };
  },

  versions() {
    const testCase = freshCase();
    testCase.ingest([inheritedValues[0]], 'seed');
    const initialLabel = testCase.publish('initial');
    const initialReport = testCase.report();
    const initialRegions = testCase.regionPosterior();

    // 继续揭晓直至确认。
    inheritedValues.slice(1).forEach((entry, i) => testCase.ingest([entry], `rest-${i}`));
    const confirmed = testCase.report();
    assert.equal(confirmed.credibility.confirmed, 'inherited');
    testCase.publish('confirmed');

    // 已发布版本仍可回溯原始区域后验与当时预测、得分。
    const snapshot = testCase.publishedVersion('initial');
    assert.equal(snapshot.label, initialLabel);
    assert.equal(snapshot.report.revealed.length, 1);
    close(snapshot.report.scores.inherited, initialReport.scores.inherited, 1e-12, 'frozen score');
    close(
      snapshot.regionPosterior.joint.means[0],
      initialRegions.joint.means[0],
      1e-12,
      'frozen region posterior',
    );
    assert.deepEqual(testCase.publishedLabels(), ['initial', 'confirmed']);
    assert.throws(() => testCase.publish('initial'), RangeError);
    return {
      labels: testCase.publishedLabels(),
      confirmed: confirmed.credibility.confirmed,
      frozenRevealed: snapshot.report.revealed.map((entry) => entry.identity),
      frozenRemaining: snapshot.report.perHypothesis.inherited.remaining.identities,
    };
  },
};

const selected = process.argv[2] ?? 'all';
const names = selected === 'all' ? Object.keys(workflows) : [selected];
for (const name of names) {
  if (!Object.hasOwn(workflows, name)) throw new Error(`Unknown workflow: ${name}`);
  console.log(JSON.stringify({ workflow: name, result: workflows[name]() }));
}
