import { location } from '../observations/location.js';

export function kernelScales({ amplitude, lengths }) {
  if (!Array.isArray(lengths) || lengths.length < 1 || lengths.length > 32 || !(amplitude > 0 && Number.isFinite(amplitude))) {
    throw new RangeError('Kernel requires 1–32 lengths and positive finite signal variance');
  }
  const scale = location(lengths, lengths.length).map((length) => {
    const inverse = (1 / length) ** 2;
    if (!(length > 0 && inverse > 0 && Number.isFinite(inverse))) throw new RangeError('Unusable kernel length scale');
    return inverse;
  });
  return Object.freeze({ amplitude, precision: Object.freeze(scale) });
}
