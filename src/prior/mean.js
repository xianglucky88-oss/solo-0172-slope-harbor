import { location } from '../observations/location.js';
import { dot } from '../matrix/dot.js';

export function priorMean(spec, width) {
  const intercept = spec?.intercept ?? 0;
  if (!Number.isFinite(intercept)) throw new RangeError('Invalid prior intercept');
  const gradient = location(spec?.gradient ?? Array(width).fill(0), width);
  return (op) => op.direction === null ? intercept + dot(gradient, op.x) : dot(gradient, op.direction);
}
