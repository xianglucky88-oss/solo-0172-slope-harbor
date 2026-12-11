export function factorReport(system) {
  let reconstructionError = 0;
  for (let i = 0; i < system.factor.length; i++) {
    for (let j = 0; j <= i; j++) {
      let estimate = 0;
      for (let k = 0; k <= j; k++) estimate += system.factor[i][k] * system.factor[j][k];
      const expected = system.gram[i][j] + (i === j ? system.jitter * Math.abs(system.gram[i][i]) : 0);
      reconstructionError = Math.max(reconstructionError, Math.abs(estimate - expected));
    }
  }
  return { jitter: system.jitter, retry: system.retry, reconstructionError };
}
