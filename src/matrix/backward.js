export function backwardSolve(lower, rhs) {
  const result = Array(rhs.length);
  for (let row = rhs.length - 1; row >= 0; row--) {
    let residual = rhs[row];
    for (let k = row + 1; k < rhs.length; k++) residual -= lower[k][row] * result[k];
    result[row] = residual / lower[row][row];
  }
  return result;
}
