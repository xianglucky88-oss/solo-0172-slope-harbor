import { dot } from '../matrix/dot.js';
import { normalInnovations } from './innovations.js';
import { semidefiniteFactor } from './semidefinite.js';

// Joint posterior draws keyed by stable region identity.
//
// Guarantees:
//   - identical seed reproduces the identical draws, regardless of how the region was
//     split into fragments or how fragments were ordered;
//   - repeated references to one regionId resolve through the same identity map, so they
//     share exactly the sampled value on every draw;
//   - fully cancelled regions sit on zero mean / zero covariance and always draw zero;
//   - innovations are consumed once per unique region in canonical regionIds order, which
//     keeps the stream deterministic even when regions alias each other.
export function drawRegions(assembled, count, seed) {
  if (!Number.isInteger(count) || count < 0 || count > 20000) throw new RangeError('Invalid posterior draw count');
  const normal = normalInnovations(seed);
  const factor = semidefiniteFactor(assembled.covariance);
  const regionCount = assembled.regionIds.length;

  const draws = Array.from({ length: count }, () => {
    const innovation = assembled.regionIds.map(normal);
    const vector = factor.map((row, i) => assembled.means[i] + dot(row, innovation));
    const byId = new Map(assembled.regionIds.map((id, i) => [id, vector[i]]));
    return {
      vector,
      // Repeated references share this lookup, guaranteeing identical values per draw.
      value: (regionId) => {
        if (!byId.has(regionId)) throw new RangeError(`Unknown region in draw: ${regionId}`);
        return byId.get(regionId);
      },
    };
  });

  return {
    regionIds: assembled.regionIds,
    count,
    seed,
    draws,
    vectors: draws.map((entry) => entry.vector),
  };
}
