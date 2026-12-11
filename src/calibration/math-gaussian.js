// 标准正态分布与对数和指数运算，全部基于 Node 标准库 Math，不引入外部依赖。

const LOG_2PI = Math.log(2 * Math.PI);
const SQRT_2PI = Math.sqrt(2 * Math.PI);
const SQRT_2 = Math.sqrt(2);

// 标准正态概率密度 φ(x)
export function normalPdf(x) {
  return Math.exp(-0.5 * x * x) / SQRT_2PI;
}

// Abramowitz & Stegun 7.1.26 系数（广泛使用、经过验证）。
const ERF_P = 0.3275911;
const ERF_A1 = 0.254829592;
const ERF_A2 = -0.284496736;
const ERF_A3 = 1.421413741;
const ERF_A4 = -1.453152027;
const ERF_A5 = 1.061405429;
// 该逼近的最大绝对误差，供需要误差边界的调用方参考。
export const NORMAL_CDF_MAX_ABSOLUTE_ERROR = 1.5e-7;

// 误差函数 erf(x)，全域；|绝对误差| < 1.5e-7。
export function erf(x) {
  const sign = x < 0 ? -1 : 1;
  const abs = Math.abs(x);
  const t = 1 / (1 + ERF_P * abs);
  const series =
    ERF_A1 * t +
    ERF_A2 * t * t +
    ERF_A3 * t ** 3 +
    ERF_A4 * t ** 4 +
    ERF_A5 * t ** 5;
  return sign * (1 - series * Math.exp(-abs * abs));
}

// 互补误差函数 erfc(x)，全域。
export function erfc(x) {
  return 1 - erf(x);
}

// 标准正态累积分布函数 Φ(x) = 0.5 * erfc(-x / sqrt(2))。
export function normalCdf(x) {
  if (x <= -8) return 0;
  if (x >= 8) return 1;
  return 0.5 * erfc(-x / SQRT_2);
}

// 标准正态生存函数 1-Φ(x)
export function normalSurvival(x) {
  return 1 - normalCdf(x);
}

// 一维高斯对数密度
export function gaussianLogDensity(value, mean, variance) {
  if (!(variance > 0 && Number.isFinite(variance))) throw new RangeError('Positive variance required for log density');
  const residual = value - mean;
  return -0.5 * (LOG_2PI + Math.log(variance) + (residual * residual) / variance);
}

// log(sum(exp(parts)))，数值稳定
export function logSumExp(parts) {
  const finite = parts.filter(Number.isFinite);
  if (!finite.length) return -Infinity;
  const largest = Math.max(...finite);
  let sum = 0;
  for (const value of finite) sum += Math.exp(value - largest);
  return largest + Math.log(sum);
}

// 区间 (lower, upper) 内的概率，支持 ±Infinity 边界
export function intervalProbability(mean, variance, lower, upper) {
  const sd = Math.sqrt(variance);
  const tail = (bound) => (bound === Infinity ? 1 : bound === -Infinity ? 0 : normalCdf((bound - mean) / sd));
  return Math.max(0, Math.min(1, tail(upper) - tail(lower)));
}
