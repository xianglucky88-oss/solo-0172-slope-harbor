export function credibleBands(posterior, multiplier = 1.96) {
  if (!(multiplier >= 0 && Number.isFinite(multiplier))) throw new RangeError('Invalid deviation multiplier');
  return posterior.means.map((mean, i) => {
    const deviation = Math.sqrt(posterior.covariance[i][i]);
    return { mean, lower: mean - multiplier * deviation, upper: mean + multiplier * deviation, deviation };
  });
}
