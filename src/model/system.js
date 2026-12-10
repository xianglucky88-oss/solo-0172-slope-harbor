import { kernelScales } from '../prior/scales.js';
import { radialKernel } from '../prior/kernel.js';
import { priorMean } from '../prior/mean.js';
import { evidence } from '../observations/evidence.js';

export function buildSystem(input, config) {
  const scales = kernelScales(config);
  const width = scales.precision.length;
  return { width, kernel: radialKernel(scales), mean: priorMean(config.mean, width), rows: evidence(input, width) };
}
