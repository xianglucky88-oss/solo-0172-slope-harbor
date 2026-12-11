// Byte accounting for the fragment prediction pipeline.
//
// Three residency categories are reported separately and never folded into the peak
// working memory:
//   - system:  the fixed fitted GP (gram, factor, alpha, observation rows, ...)
//   - input:   the caller's fragment batch, held for the whole prediction
//   - output:  region means, covariance, samples and the precision report
//
// `working` tracks transient scratch allocated only while a prediction runs. The peak is
// captured on every allocation, which is what must grow below quadratic in the fragment
// count when the fitted system, region count, dimension and precision budget are fixed.
const FLOAT64_BYTES = 8;

export class MemoryAccount {
  constructor(label = 'working') {
    this.label = label;
    this.current = 0;
    this.peak = 0;
    this.allocations = 0;
  }

  allocate(bytes) {
    this.current += bytes;
    if (this.current > this.peak) this.peak = this.current;
    this.allocations += 1;
    return bytes;
  }

  release(bytes) {
    this.current -= bytes;
    if (this.current < 0) this.current = 0;
  }

  // Track a scoped scratch buffer: bytes are released automatically on exit, including
  // exceptions, so nested loops cannot leak peak accounting across fragment iterations.
  scope(bytes) {
    this.allocate(bytes);
    let released = false;
    const release = () => {
      if (released) return;
      released = true;
      this.release(bytes);
    };
    return { release };
  }

  snapshot() {
    return Object.freeze({ label: this.label, peakBytes: this.peak, currentBytes: this.current, allocations: this.allocations });
  }
}

export function float64Bytes(count) {
  return count * FLOAT64_BYTES;
}

// Tensor quadrature node: `x` width coordinates plus one weight.
export function nodeBytes(width) {
  return float64Bytes(width + 1);
}

// Size of a region covariance/mean output object, kept distinct from working scratch.
export function outputBytes(regionCount, drawCount = 0) {
  const means = float64Bytes(regionCount);
  const covariance = float64Bytes(regionCount * regionCount);
  const draws = float64Bytes(regionCount * drawCount);
  return means + covariance + draws;
}

// Static residency of the fitted system inputs the prediction depends on.
export function systemResidency(system) {
  const n = system.rows.length;
  const width = system.width;
  const gram = float64Bytes(n * n);
  const factor = float64Bytes(n * (n + 1) / 2);
  const vectors = float64Bytes(n * 3); // alpha, whitened, residual-equivalent storage
  const rows = (float64Bytes(width) + float64Bytes(width) + 3 * 8) * n;
  return gram + factor + vectors + rows;
}

// Input residency: the fragment descriptors retained for the call.
export function inputResidency(fragments, width) {
  const perFragment = float64Bytes(2 * width + 1) + 16; // lower, upper/size, weight plus object overhead
  return fragments.length * perFragment;
}
