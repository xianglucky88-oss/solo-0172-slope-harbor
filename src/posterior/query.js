import { operator } from '../observations/operator.js';
import { crossProjection } from './cross.js';
import { posteriorCovariance } from './covariance.js';

export function queryPosterior(system, inputs) {
  if (!Array.isArray(inputs) || !inputs.length || inputs.length > 128) throw new RangeError('Expected 1–128 query operators');
  const query = inputs.map((datum) => operator(datum, system.width));
  const projection = query.map((item) => crossProjection(system, item));
  return { means: projection.map(({ mean }) => mean), covariance: posteriorCovariance(query, projection, system.kernel) };
}
