import { cholesky } from '../matrix/cholesky.js';
import { forwardSolve } from '../matrix/forward.js';
import { backwardSolve } from '../matrix/backward.js';
import { logDeterminant } from '../matrix/logdet.js';
import { gaussianLogDensity } from './math-gaussian.js';

// 联合高斯分布：均值向量 + 对称协方差矩阵（普通二维数组）
export function jointGaussian(mean, covariance) {
  if (!Array.isArray(mean) || !Array.isArray(covariance) || covariance.length !== mean.length) {
    throw new RangeError('Joint Gaussian mean and covariance dimensions disagree');
  }
  if (!mean.every(Number.isFinite) || !covariance.every((row) => row.length === mean.length)) {
    throw new RangeError('Joint Gaussian contains malformed entries');
  }
  return Object.freeze({ mean: mean.slice(), covariance: covariance.map((row) => row.slice()) });
}

function submatrix(covariance, rows, cols) {
  return rows.map((row) => cols.map((col) => covariance[row][col]));
}

function subvector(mean, rows) {
  return rows.map((row) => mean[row]);
}

// 高斯条件化：给定 observed 索引上的取值，返回 target 索引的条件均值/协方差，
// 以及对观测块的 Cholesky 分解（供顺序纳入复用）。
export function conditionGaussian(gaussian, observed, values, targets, jitterLimit = 1e-10) {
  const observedCount = observed.length;
  const targetCount = targets.length;
  if (observedCount === 0) {
    return {
      mean: subvector(gaussian.mean, targets),
      covariance: submatrix(gaussian.covariance, targets, targets),
      factor: null,
      residual: [],
    };
  }
  const block = submatrix(gaussian.covariance, observed, observed);
  const { factor, jitter } = guardedFactorWithJitter(block, jitterLimit);
  const residual = observed.map((index, k) => values[k] - gaussian.mean[index]);
  const whitened = forwardSolve(factor, residual);
  const alpha = backwardSolve(factor, whitened);
  const cross = submatrix(gaussian.covariance, targets, observed);
  const mean = targets.map((target, row) => {
    let value = gaussian.mean[target];
    for (let k = 0; k < observedCount; k++) value += cross[row][k] * alpha[k];
    return value;
  });
  const projected = cross.map((row) => forwardSolve(factor, row));
  const prior = submatrix(gaussian.covariance, targets, targets);
  const covariance = prior.map((row, i) =>
    row.map((value, j) => {
      let reduction = 0;
      for (let k = 0; k < observedCount; k++) reduction += projected[i][k] * projected[j][k];
      const result = value - reduction;
      return i === j ? Math.max(0, result - (jitter || 0)) : result;
    }),
  );
  return { mean, covariance, factor, residual, jitter };
}

// 观测块联合对数密度（含观测协方差），同时返回分解以便复用
export function observedLogDensity(gaussian, observed, values, jitterLimit = 1e-10) {
  const block = submatrix(gaussian.covariance, observed, observed);
  const { factor, jitter } = guardedFactorWithJitter(block, jitterLimit);
  const mean = subvector(gaussian.mean, observed);
  const whitened = forwardSolve(factor, values.map((value, k) => value - mean[k]));
  const alpha = backwardSolve(factor, whitened);
  let quadratic = 0;
  for (let k = 0; k < observed.length; k++) quadratic += whitened[k] * whitened[k];
  let logDensity = -0.5 * (observed.length * Math.log(2 * Math.PI) + logDeterminant(factor) + quadratic);
  return { logDensity, factor, jitter, mean, varianceDiagonal: block.map((row, i) => row[i]) };
}

// 逐个观测的条件对数得分序列：每个值相对“此前观测”预测分布的对数密度。
// 返回每步的预测均值、测量方差、残差、对数得分，以及累计得分。
export function sequentialScores(gaussian, orderedIndices, orderedValues, jitterLimit = 1e-10) {
  const observed = [];
  const values = [];
  const steps = [];
  let cumulative = 0;
  for (let step = 0; step < orderedIndices.length; step++) {
    const index = orderedIndices[step];
    const value = orderedValues[step];
    const prediction = conditionGaussian(gaussian, observed, values, [index], jitterLimit);
    const mean = prediction.mean[0];
    const variance = Math.max(prediction.covariance[0][0], 0);
    const logScore = gaussianLogDensity(value, mean, variance);
    cumulative += logScore;
    steps.push({
      index,
      order: step,
      mean,
      variance,
      residual: value - mean,
      logScore,
      cumulative,
    });
    observed.push(index);
    values.push(value);
  }
  return steps;
}

function guardedFactorWithJitter(gram, relativeLimit) {
  const scale = Math.max(0, ...gram.map((row, i) => Math.abs(row[i])));
  let jitter = 0;
  for (let retry = 0; retry <= 16; retry++) {
    const factor = cholesky(gram, jitter);
    if (factor !== null) return { factor, jitter, retry };
    if (relativeLimit === 0) break;
    const limit = scale * relativeLimit;
    const next = jitter === 0 ? Math.min(scale * Number.EPSILON, limit) : Math.min(jitter * 10, limit);
    if (!(next > jitter && Number.isFinite(next))) break;
    jitter = next;
  }
  throw new RangeError('Covariance is not positive definite within diagonal jitter budget');
}

// 求解 a x^2 + b x + c 与零比较的区间（可能为空、单点或无界）。
// direction='le' 解 <=0；direction='ge' 解 >=0。
// 返回 { intervals: [[lower, upper]], always }，always 表示全体实数满足。
export function quadraticInequalityIntervals(a, b, c, tolerance = 1e-12, direction = 'le') {
  if (direction === 'ge') {
    const complement = quadraticInequalityIntervals(a, b, c, tolerance, 'le');
    if (complement.always) return { always: false, intervals: [] };
    if (!complement.intervals.length) return { always: true, intervals: [[-Infinity, Infinity]] };
    // 对 <=0 的解集取补集。
    const intervals = [];
    if (complement.intervals[0][0] !== -Infinity) intervals.push([-Infinity, complement.intervals[0][0]]);
    for (let k = 0; k < complement.intervals.length - 1; k++) {
      intervals.push([complement.intervals[k][1], complement.intervals[k + 1][0]]);
    }
    const last = complement.intervals.at(-1);
    if (last[1] !== Infinity) intervals.push([last[1], Infinity]);
    return { always: false, intervals };
  }
  const scale = Math.max(1, Math.abs(a), Math.abs(b), Math.abs(c));
  const zero = (value) => Math.abs(value) <= tolerance * scale;
  if (zero(a)) {
    if (zero(b)) return zero(c) || c <= 0 ? { always: true, intervals: [[-Infinity, Infinity]] } : { always: false, intervals: [] };
    const root = -c / b;
    return b > 0
      ? { always: false, intervals: [[-Infinity, root]] }
      : { always: false, intervals: [[root, Infinity]] };
  }
  const discriminant = b * b - 4 * a * c;
  // 无实根：符号处处与 a 相同（顶点处取极值）。
  if (discriminant < -tolerance * scale * scale) {
    // a>0 开口向上且整体为正 -> 无解；a<0 开口向下且整体为负 -> 恒成立。
    return a > 0
      ? { always: false, intervals: [] }
      : { always: true, intervals: [[-Infinity, Infinity]] };
  }
  const rootDisc = Math.sqrt(Math.max(0, discriminant));
  const root1 = (-b - rootDisc) / (2 * a);
  const root2 = (-b + rootDisc) / (2 * a);
  const low = Math.min(root1, root2);
  const high = Math.max(root1, root2);
  if (a > 0) {
    // 开口向上：两根之外为正、之间为负。
    return { always: false, intervals: discriminant === 0 ? [[low, low]] : [[low, high]] };
  }
  // 开口向下：两根之间为正、之外为负。
  return { always: false, intervals: [[-Infinity, low], [high, Infinity]] };
}
