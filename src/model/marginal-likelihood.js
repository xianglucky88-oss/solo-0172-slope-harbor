import { dot } from '../matrix/dot.js';
import { logDeterminant } from '../matrix/logdet.js';

export function marginalLikelihood(system) {
  const residualTerm = dot(system.whitened, system.whitened);
  const determinantTerm = logDeterminant(system.factor);
  return { residualTerm, determinantTerm, logLikelihood: -(residualTerm + determinantTerm + system.rows.length * Math.log(2 * Math.PI)) / 2 };
}
