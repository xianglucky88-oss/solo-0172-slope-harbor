import { evidence } from '../observations/evidence.js';
import { queryPosterior } from '../posterior/query.js';
import { predictiveLoss } from './predictive.js';

export function holdout(system, inputs) {
  const targets = evidence(inputs, system.width);
  if (targets.length > 128) throw new RangeError('Expected at most 128 holdout targets');
  const fittedIds = new Set(system.rows.map(({ id }) => id));
  if (targets.some(({ id }) => fittedIds.has(id))) throw new RangeError('Holdout identifiers overlap the fit');
  const query = targets.map((row) => ({ x: row.x, direction: row.direction ?? undefined }));
  const posterior = queryPosterior(system, query);
  const rows = targets.map((obs, i) => ({ id: obs.id, ...predictiveLoss({ y: obs.y, mean: posterior.means[i], variance: posterior.covariance[i][i] + obs.variance }) }));
  return { rows, meanLoss: rows.reduce((sum, row) => sum + row.loss, 0) / rows.length };
}
