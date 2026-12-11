export function cholesky(gram, jitter, scales) {
  const n = gram.length;
  const lower = Array.from({ length: n }, (_, i) => new Float64Array(i + 1));
  for (let row = 0; row < n; row++) {
    for (let col = 0; col <= row; col++) {
      let remainder = gram[row][col] + (row === col ? jitter * scales[row] : 0);
      for (let k = 0; k < col; k++) remainder -= lower[row][k] * lower[col][k];
      if (row === col) {
        if (!(remainder > 0 && Number.isFinite(remainder))) return null;
        lower[row][col] = Math.sqrt(remainder);
      } else {
        lower[row][col] = remainder / lower[col][col];
      }
    }
  }
  return lower;
}
