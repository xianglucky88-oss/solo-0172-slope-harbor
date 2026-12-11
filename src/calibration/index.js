// 校准归属与留出批双解释评价的公开入口。
export { createCalibrationCase } from './engine.js';
export { buildStudy, validateHoldout } from './records.js';
export { fitStudyPosterior, holdoutJoint, projectRegions } from './hypotheses.js';
export { compareIngestionPaths, covariancePairs, withinTolerance } from './compare.js';
export {
  conditionGaussian,
  sequentialScores,
  observedLogDensity,
  quadraticInequalityIntervals,
} from './linear-gaussian.js';
export { normalCdf, gaussianLogDensity, intervalProbability, logSumExp } from './math-gaussian.js';
