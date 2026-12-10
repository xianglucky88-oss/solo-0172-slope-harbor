import { trainingGram } from '../matrix/training-gram.js';
import { guardedFactor } from '../matrix/jitter.js';
import { forwardSolve } from '../matrix/forward.js';
import { backwardSolve } from '../matrix/backward.js';
import { buildSystem } from './system.js';

export function fitSystem(input, config) {
  const system = buildSystem(input, config);
  const residual = system.rows.map((row) => row.y - system.mean(row));
  const gram = trainingGram(system.rows, system.kernel);
  const { factor, jitter, retry } = guardedFactor(gram, config.jitterLimit);
  const whitened = forwardSolve(factor, residual);
  const alpha = backwardSolve(factor, whitened);
  if (![...whitened, ...alpha].every(Number.isFinite)) throw new RangeError('Training solve exceeds numeric range');
  return { ...system, gram, factor, jitter, retry, whitened, alpha };
}
