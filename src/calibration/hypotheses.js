// 两种解释下“潜变量 + 留出读数”的联合高斯分布，以及对拟合记录的后验投影。
//
// H0 沿用指定校准：留出读数上的校准潜变量就是研究中已登记的各校准批偏移，
//   其先验/后验与拟合记录完全一致（同一轮校准）。
// H1 全新独立校准：全批共用一个新的零均值高斯偏移，与研究中任何校准批独立，
//   每条读数以自身有符号系数作用于该偏移。

import { conditionGaussian, jointGaussian } from './linear-gaussian.js';
import { symmetric } from '../matrix/symmetric.js';

function multiply(matrix, vector) {
  return matrix.map((row) => row.reduce((sum, value, col) => sum + value * vector[col], 0));
}

function multiplyAB(A, B) {
  const rows = A.length;
  const inner = B.length;
  const cols = B[0].length;
  const result = Array.from({ length: rows }, () => new Float64Array(cols));
  for (let i = 0; i < rows; i++) {
    for (let k = 0; k < inner; k++) {
      const aik = A[i][k];
      if (aik === 0) continue;
      for (let j = 0; j < cols; j++) result[i][j] += aik * B[k][j];
    }
  }
  return Array.from(result, (row) => Array.from(row));
}

function transpose(matrix) {
  return matrix[0].map((_, col) => matrix.map((row) => row[col]));
}

function addDiagonal(matrix, diagonals) {
  return matrix.map((row, i) => row.map((value, j) => (i === j ? value + diagonals[i] : value)));
}

// 用拟合读数条件化潜变量先验，返回潜变量后验均值与协方差。
export function fitStudyPosterior(study, jitterLimit = 1e-10) {
  const latentCount = study.latentCount;
  const rows = study.fitReadings.length;
  const P = study.latentCovariance;
  const B = study.fitDesign;
  const BP = multiplyAB(B, P); // rows x latentCount
  const cross = transpose(BP); // latentCount x rows: P B^T
  const block = addDiagonal(multiplyAB(BP, transpose(B)), study.fitNoise);
  const fullCov = [];
  for (let i = 0; i < latentCount; i++) {
    fullCov.push(P[i].slice().concat(cross[i]));
  }
  for (let j = 0; j < rows; j++) {
    const line = [];
    for (let i = 0; i < latentCount; i++) line.push(cross[i][j]);
    for (let k = 0; k < rows; k++) line.push(block[j][k]);
    fullCov.push(line);
  }
  const fullMean = study.latentMean.slice().concat(multiply(B, study.latentMean));
  const full = jointGaussian(fullMean, fullCov);
  const latentIndices = Array.from({ length: latentCount }, (_, i) => i);
  const observationIndices = Array.from({ length: rows }, (_, i) => latentCount + i);
  const posterior = conditionGaussian(full, observationIndices, study.fitValues, latentIndices, jitterLimit);
  return { mean: posterior.mean, covariance: posterior.covariance, block };
}

function holdoutFieldDesign(study, holdout) {
  return holdout.map((row) => {
    const line = new Float64Array(study.latentCount);
    const specimen = study.specimens.get(row.specimen);
    for (const { region, weight } of row.weights) line[specimen.index[region]] += weight;
    return Array.from(line);
  });
}

function holdoutCalibrationColumn(study, holdout, inherited) {
  if (inherited) {
    return holdout.map((row) => {
      const batch = study.calibrationBatches.get(row.calibrationBatch);
      const line = new Float64Array(study.latentCount);
      line[batch.index] = row.coefficient;
      return Array.from(line);
    });
  }
  return holdout.map(() => new Float64Array(1).fill(0));
}

// 构造某一解释下全部留出读数的联合预测高斯（先于任何留出揭晓）。
// 潜变量均值/协方差为研究后验（已条件化于拟合记录）。
export function holdoutJoint(study, posterior, holdout, { inherited, newCalibrationVariance }) {
  const fieldDesign = holdoutFieldDesign(study, holdout);
  const noise = holdout.map((row) => row.noiseVariance);
  const latentMean = posterior.mean;
  const latentCov = posterior.covariance;

  if (inherited) {
    const calibrationDesign = holdoutCalibrationColumn(study, holdout, true);
    const design = fieldDesign.map((line, i) => line.map((value, k) => value + calibrationDesign[i][k]));
    const mean = multiply(design, latentMean);
    const covariance = addDiagonal(multiplyAB(multiplyAB(design, latentCov), transpose(design)), noise);
    return jointGaussian(mean, covariance);
  }

  if (!(Number.isFinite(newCalibrationVariance) && newCalibrationVariance >= 0)) {
    throw new RangeError('New calibration interpretation needs a known non-negative calibration variance');
  }
  const fieldMean = multiply(fieldDesign, latentMean);
  const fieldCov = multiplyAB(multiplyAB(fieldDesign, latentCov), transpose(fieldDesign));
  const coefficientColumn = holdout.map((row) => row.coefficient);
  const calibrationCov = symmetric(holdout.length, (i, j) =>
    coefficientColumn[i] * coefficientColumn[j] * newCalibrationVariance,
  ).map((row) => Array.from(row));
  const covariance = addDiagonal(
    fieldCov.map((row, i) => row.map((value, j) => value + calibrationCov[i][j])),
    noise,
  );
  return jointGaussian(fieldMean, covariance);
}

// 在给定潜变量后验上取按 试样→区域 对齐的区域联合后验，并附带校准批后验。
export function projectRegions(study, posterior) {
  const bySpecimen = new Map();
  for (const specimen of study.specimens.values()) {
    const entries = specimen.regions.map((region) => {
      const index = specimen.index[region.id];
      return {
        specimen: specimen.id,
        region: region.id,
        latentIndex: index,
        mean: posterior.mean[index],
        variance: posterior.covariance[index][index],
      };
    });
    bySpecimen.set(specimen.id, Object.freeze(entries));
  }
  const calibration = [];
  for (const batch of study.calibrationBatches.values()) {
    calibration.push({
      batch: batch.id,
      latentIndex: batch.index,
      mean: posterior.mean[batch.index],
      variance: posterior.covariance[batch.index][batch.index],
    });
  }
  const indices = study.regionOrder.map((entry) => entry.index);
  const joint = {
    means: indices.map((index) => posterior.mean[index]),
    covariance: indices.map((_, i) => indices.map((_, j) => posterior.covariance[indices[i]][indices[j]])),
    order: study.regionOrder,
  };
  return { bySpecimen, calibration: Object.freeze(calibration), joint: Object.freeze(joint) };
}
