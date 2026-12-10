import { symmetric } from './symmetric.js';

export function trainingGram(rows, kernel) {
  return symmetric(rows.length, (i, j) => kernel(rows[i], rows[j]) + (i === j ? rows[i].variance : 0));
}
