import { fitSystem } from './fit.js';
import { factorReport } from './factor-report.js';
import { leaveOneOut } from './leave-one.js';
import { marginalLikelihood } from './marginal-likelihood.js';
import { queryPosterior } from '../posterior/query.js';
import { holdout } from '../validation/holdout.js';
import { jointIntegrals } from '../integral/joint.js';
import { compareOrders } from '../integral/refinement.js';
import { regionBatch } from '../integral/region-batch-api.js';
import { SYSTEM_HANDLE } from './system-handle.js';

export function fitIntegral(inputs, config) {
  if (!Array.isArray(config.lengths) || config.lengths.length > 3) throw new RangeError('Tensor product integration supports at most three axes');
  const system = fitSystem(inputs, config);
  return Object.freeze({
    [SYSTEM_HANDLE]: system,
    integrate: (regions, order = 8) => jointIntegrals(system, regions, order),
    refine: (regions, coarse, fine) => compareOrders(system, regions, coarse, fine),
    regions: (fragments, options) => regionBatch(system, fragments, options),
    points: (targets) => queryPosterior(system, targets),
    validate: (targets) => holdout(system, targets),
    leaveOneOut: () => leaveOneOut(system),
    likelihood: () => marginalLikelihood(system),
    diagnostics: () => factorReport(system),
  });
}
