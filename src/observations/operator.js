import { location } from './location.js';

export function operator(input, width) {
  const x = location(input.x, width);
  if (input.direction === undefined) return Object.freeze({ x, direction: null });
  const direction = location(input.direction, width);
  if (direction.every((v) => v === 0)) throw new RangeError('Directional observation needs a nonzero direction');
  return Object.freeze({ x, direction });
}
