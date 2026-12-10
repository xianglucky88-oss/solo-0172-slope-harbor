import { displacement } from './displacement.js';
import { derivativeFactor } from './cross-derivative.js';

export function radialKernel(scales) {
  return (left, right) => {
    const { projected, squaredDistance } = displacement(left.x, right.x, scales.precision);
    const signal = scales.amplitude * Math.exp(-squaredDistance / 2);
    if (signal === 0) return 0;
    const value = signal * derivativeFactor(left.direction, right.direction, projected, scales.precision);
    if (!Number.isFinite(value)) throw new RangeError('Covariance exceeds numeric range');
    return value;
  };
}
