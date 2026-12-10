export function predictiveLoss({ y, mean, variance }) {
  if (!(variance > 0 && Number.isFinite(variance))) throw new RangeError('Positive predictive variance required');
  const residual = y - mean;
  return { residual, loss: 0.5 * (Math.log(2 * Math.PI * variance) + residual * residual / variance) };
}
