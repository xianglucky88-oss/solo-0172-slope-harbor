export function forwardSolve(lower, rhs) {
  return Array.from(rhs).reduce((result, value, row) => {
    let residual = value;
    for (let k = 0; k < row; k++) residual -= lower[row][k] * result[k];
    result.push(residual / lower[row][row]);
    return result;
  }, []);
}
