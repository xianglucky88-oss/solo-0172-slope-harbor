export function logDeterminant(lower) {
  return 2 * lower.reduce((sum, row, i) => sum + Math.log(row[i]), 0);
}
