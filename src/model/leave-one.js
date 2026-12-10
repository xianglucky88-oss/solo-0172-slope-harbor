import { inverseDiagonal } from '../matrix/inverse-diagonal.js';

export function leaveOneOut(system) {
  const precision = inverseDiagonal(system.factor);
  return system.rows.map((row, i) => ({ id: row.id, mean: row.y - system.alpha[i] / precision[i], variance: 1 / precision[i] }));
}
