export function semidefiniteFactor(matrix) {
  const n = matrix.length;
  const factor = Array.from({ length: n }, (_, i) => Array(i + 1).fill(0));
  const scale = Math.max(...matrix.map((row, i) => Math.abs(row[i])));
  const tolerance = 128 * Number.EPSILON * Math.max(1, n) * scale;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let residual = matrix[i][j];
      for (let k = 0; k < j; k++) residual -= factor[i][k] * factor[j][k];
      if (i === j && residual > 0) factor[i][j] = Math.sqrt(residual);
      else if (i !== j && factor[j][j] > 0) factor[i][j] = residual / factor[j][j];
      else if (Math.abs(residual) > tolerance) throw new RangeError('Joint posterior matrix is not positive semidefinite');
    }
  }
  return factor;
}
