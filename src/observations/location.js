export function location(values, width) {
  if (!Array.isArray(values) || values.length !== width || values.some((v) => !Number.isFinite(v))) {
    throw new RangeError(`Expected ${width} finite coordinates`);
  }
  return Object.freeze([...values]);
}
