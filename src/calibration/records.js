// 分批拟合记录与留出读数登记的校验、潜变量对齐与设计矩阵构建。
//
// 潜变量分两类：
//   1) 各试样的区域后验量（按 试样→区域 对齐）；
//   2) 校准批次的零均值高斯偏移，同一校准批号共用一个潜变量。
// 每条读数 = 区域量的线性算子 + 有符号系数 * 校准偏移 + 独立高斯噪声。

function finitePositive(value, label) {
  if (!Number.isFinite(value) || value < 0) throw new RangeError(`${label} must be a finite non-negative number`);
  return value;
}

function nonemptyString(value, label) {
  if (typeof value !== 'string' || !value) throw new RangeError(`${label} must be a non-empty string`);
  return value;
}

// 读取读数的场算子：默认对单个区域权重 1；也可给出 weights 做区域线性组合。
function fieldWeights(row, specimenRecord, specimenId) {
  if (row.weights === undefined) {
    if (!Object.hasOwn(specimenRecord.index, row.region)) {
      throw new RangeError(`Reading ${row.id} references unknown region ${specimenId}/${row.region}`);
    }
    return [{ region: row.region, weight: 1 }];
  }
  if (!Array.isArray(row.weights) || !row.weights.length) {
    throw new RangeError(`Reading ${row.id} needs a region or non-empty weights list`);
  }
  return row.weights.map((entry) => {
    if (!Object.hasOwn(specimenRecord.index, entry.region)) {
      throw new RangeError(`Reading ${row.id} references unknown region ${specimenId}/${entry.region}`);
    }
    if (!Number.isFinite(entry.weight)) throw new RangeError(`Reading ${row.id} has a non-finite region weight`);
    return { region: entry.region, weight: entry.weight };
  });
}

export function buildStudy(spec) {
  if (!spec || typeof spec !== 'object') throw new RangeError('Study specification required');
  if (!Array.isArray(spec.specimens) || !spec.specimens.length) throw new RangeError('At least one specimen required');
  if (!Array.isArray(spec.readings) || !spec.readings.length) throw new RangeError('At least one fitted reading required');

  const latentKeys = [];
  const latentMean = [];
  const latentVariance = [];
  const specimens = new Map();
  const regionOrder = [];

  for (const specimen of spec.specimens) {
    const specimenId = nonemptyString(specimen.id, 'Specimen id');
    if (specimens.has(specimenId)) throw new RangeError(`Duplicate specimen id ${specimenId}`);
    if (!Array.isArray(specimen.regions) || !specimen.regions.length) {
      throw new RangeError(`Specimen ${specimenId} needs at least one region`);
    }
    const index = {};
    const regions = [];
    for (const region of specimen.regions) {
      const regionId = nonemptyString(region.id, 'Region id');
      if (Object.hasOwn(index, regionId)) throw new RangeError(`Duplicate region ${specimenId}/${regionId}`);
      const key = `${specimenId}\u0000${regionId}`;
      index[regionId] = latentKeys.length;
      latentKeys.push({ kind: 'region', specimen: specimenId, region: regionId, key });
      latentMean.push(Number.isFinite(region.mean) ? region.mean : 0);
      latentVariance.push(finitePositive(region.variance, `Prior variance for ${key}`));
      regions.push({ id: regionId, mean: latentMean.at(-1), variance: latentVariance.at(-1) });
      regionOrder.push({ specimen: specimenId, region: regionId, index: latentKeys.length - 1 });
    }
    specimens.set(specimenId, { id: specimenId, index, regions });
  }

  const calibrationBatches = new Map();
  const batchInput = spec.calibrationBatches ?? {};
  if (typeof batchInput !== 'object' || Array.isArray(batchInput)) {
    throw new RangeError('calibrationBatches must map batch id to known variance');
  }
  for (const [batchId, variance] of Object.entries(batchInput)) {
    nonemptyString(batchId, 'Calibration batch id');
    if (calibrationBatches.has(batchId)) throw new RangeError(`Duplicate calibration batch ${batchId}`);
    calibrationBatches.set(batchId, {
      id: batchId,
      index: latentKeys.length,
      variance: finitePositive(variance, `Calibration variance for ${batchId}`),
    });
    latentKeys.push({ kind: 'calibration', batch: batchId, key: `batch:${batchId}` });
    latentMean.push(0);
    latentVariance.push(variance);
  }

  const readingIds = new Set();
  const fitReadings = spec.readings.map((row) => {
    const id = nonemptyString(row.id, 'Reading id');
    if (readingIds.has(id)) throw new RangeError(`Duplicate fitted reading id ${id}`);
    readingIds.add(id);
    const specimenId = nonemptyString(row.specimen, 'Reading specimen');
    if (!specimens.has(specimenId)) throw new RangeError(`Reading ${id} references unknown specimen ${specimenId}`);
    const batchId = nonemptyString(row.calibrationBatch, 'Reading calibrationBatch');
    if (!calibrationBatches.has(batchId)) throw new RangeError(`Reading ${id} references unknown calibration batch ${batchId}`);
    if (!Number.isFinite(row.coefficient)) throw new RangeError(`Reading ${id} needs a finite signed coefficient`);
    const noiseVariance = finitePositive(row.noiseVariance, `Reading ${id} noise variance`);
    if (!Number.isFinite(row.y)) throw new RangeError(`Reading ${id} needs a finite observed value`);
    const specimen = specimens.get(specimenId);
    const weights = fieldWeights(row, specimen, specimenId);
    return Object.freeze({
      id,
      specimen: specimenId,
      weights: Object.freeze(weights.map((entry) => Object.freeze({ ...entry }))),
      calibrationBatch: batchId,
      coefficient: row.coefficient,
      noiseVariance,
      y: row.y,
    });
  });

  const latentCount = latentKeys.length;
  const priorCovariance = latentVariance.map((variance, i) => {
    const line = new Float64Array(latentCount);
    line[i] = variance;
    return Array.from(line);
  });
  const fitDesign = fitReadings.map((row) => {
    const line = new Float64Array(latentCount);
    for (const { region, weight } of row.weights) line[specimens.get(row.specimen).index[region]] += weight;
    line[calibrationBatches.get(row.calibrationBatch).index] += row.coefficient;
    return Array.from(line);
  });

  return Object.freeze({
    latentCount,
    latentKeys: Object.freeze(latentKeys.map((entry) => Object.freeze({ ...entry }))),
    latentMean: Object.freeze(latentMean.slice()),
    latentCovariance: priorCovariance.map((row) => Object.freeze(row.slice())),
    regionOrder: Object.freeze(regionOrder.map((entry) => Object.freeze({ ...entry }))),
    specimens,
    calibrationBatches,
    fitReadings: Object.freeze(fitReadings),
    fitDesign: Object.freeze(fitDesign.map((row) => Object.freeze(row.slice()))),
    fitNoise: Object.freeze(fitReadings.map((row) => row.noiseVariance)),
    fitValues: Object.freeze(fitReadings.map((row) => row.y)),
  });
}

// 校验留出批登记：身份唯一、顺序唯一、引用的试样/区域/校准批存在。
export function validateHoldout(study, holdout, options = {}) {
  if (!Array.isArray(holdout) || !holdout.length) throw new RangeError('At least one holdout reading required');
  const ids = new Set(study.fitReadings.map((row) => row.id));
  const orders = new Set();
  const records = holdout.map((row) => {
    const id = nonemptyString(row.id, 'Holdout reading id');
    if (ids.has(id)) throw new RangeError(`Holdout id ${id} overlaps fitted readings`);
    ids.add(id);
    if (!Number.isInteger(row.order) || row.order < 0) throw new RangeError(`Holdout ${id} needs a non-negative integer order`);
    if (orders.has(row.order)) throw new RangeError(`Duplicate holdout registration order ${row.order}`);
    orders.add(row.order);
    const specimenId = nonemptyString(row.specimen, 'Holdout specimen');
    if (!study.specimens.has(specimenId)) throw new RangeError(`Holdout ${id} references unknown specimen ${specimenId}`);
    if (!Number.isFinite(row.coefficient)) throw new RangeError(`Holdout ${id} needs a finite signed coefficient`);
    const noiseVariance = finitePositive(row.noiseVariance, `Holdout ${id} noise variance`);
    const specimen = study.specimens.get(specimenId);
    const weights = fieldWeights(row, specimen, specimenId);
    const calibrationBatch = row.calibrationBatch === undefined ? null : nonemptyString(row.calibrationBatch, 'Holdout calibrationBatch');
    if (calibrationBatch !== null && !study.calibrationBatches.has(calibrationBatch)) {
      throw new RangeError(`Holdout ${id} references unknown calibration batch ${calibrationBatch}`);
    }
    if (options.requireCalibrationBatch && calibrationBatch === null) {
      throw new RangeError(`Holdout ${id} must name a calibration batch for the inherited interpretation`);
    }
    if (row.y !== undefined && !Number.isFinite(row.y)) throw new RangeError(`Holdout ${id} observed value must be finite`);
    return Object.freeze({
      id,
      order: row.order,
      specimen: specimenId,
      weights: Object.freeze(weights.map((entry) => Object.freeze({ ...entry }))),
      calibrationBatch,
      coefficient: row.coefficient,
      noiseVariance,
      y: row.y === undefined ? null : row.y,
    });
  });
  return Object.freeze(records.sort((a, b) => a.order - b.order));
}
