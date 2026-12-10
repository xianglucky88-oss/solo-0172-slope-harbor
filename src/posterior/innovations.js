export function normalInnovations(seed) {
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) throw new RangeError('Invalid innovation seed');
  let state = seed >>> 0;
  function uniform() {
    state = (state + 0x9e3779b9) >>> 0;
    let value = Math.imul(state ^ (state >>> 16), 0x21f0aaad);
    value = Math.imul(value ^ (value >>> 15), 0x735a2d97);
    return ((value ^ (value >>> 15)) >>> 0) / 4294967296;
  }
  return () => {
    let u, v, radius;
    do {
      u = 2 * uniform() - 1;
      v = 2 * uniform() - 1;
      radius = u * u + v * v;
    } while (radius === 0 || radius >= 1);
    return u * Math.sqrt(-2 * Math.log(radius) / radius);
  };
}
