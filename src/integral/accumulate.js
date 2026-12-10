export function compensatedSum() {
  let sum = 0;
  let error = 0;
  return {
    add(value) {
      const residual = value - error;
      const next = sum + residual;
      error = next - sum - residual;
      sum = next;
    },
    value: () => sum,
  };
}
