export function symmetric(count, cell) {
  const result = Array.from({ length: count }, () => new Float64Array(count));
  for (let row = 0; row < count; row++) {
    for (let col = 0; col <= row; col++) result[col][row] = result[row][col] = cell(row, col);
  }
  return result;
}
