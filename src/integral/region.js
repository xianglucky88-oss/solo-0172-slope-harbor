import { location } from '../observations/location.js';

export function integrationRegion(bounds, width) {
  const lower = location(bounds.lower, width);
  const upper = location(bounds.upper, width);
  const size = lower.map((v, i) => upper[i] - v);
  if (size.some((span) => !(span > 0 && Number.isFinite(span)))) throw new RangeError('Region bounds must strictly increase on each axis');
  return { lower, size };
}
