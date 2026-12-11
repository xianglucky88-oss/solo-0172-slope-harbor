import { displacement } from './displacement.js';
import { derivativeFactor } from './cross-derivative.js';

export function radialKernel(scales) {
  return (left, right) => {
    const { projected, squaredDistance } = displacement(left.x, right.x, scales.precision);
    const factor = derivativeFactor(left.direction, right.direction, projected, scales.precision);
    const signal = scales.amplitude * Math.exp(-squaredDistance / 2);
    const value = signal * factor;
    if (signal === 0 && factor !== 0 && Number.isFinite(factor)) {
      // The exponential decay underflowed to zero on its own, but the full
      // covariance can still be representable once the derivative factor's
      // magnitude is folded in (e.g. distant directional readings expressed
      // in large units). Recover the product in log space; it returns zero
      // only when the product itself is not representable.
      const logMagnitude = Math.log(scales.amplitude) + Math.log(Math.abs(factor)) - squaredDistance / 2;
      return Math.sign(factor) * Math.exp(logMagnitude);
    }
    if (!Number.isFinite(value)) throw new RangeError('Covariance exceeds numeric range');
    return value;
  };
}
