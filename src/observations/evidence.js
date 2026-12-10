import { operator } from './operator.js';

export function evidence(rows, width) {
  if (!Array.isArray(rows) || rows.length < 1 || rows.length > 512) throw new RangeError('Expected 1–512 observations');
  const ids = new Set();
  return rows.map((row) => {
    if (typeof row.id !== 'string' || !row.id || ids.has(row.id)) throw new RangeError('Observation identifiers must be unique');
    if (!Number.isFinite(row.y) || !Number.isFinite(row.variance) || row.variance < 0) throw new RangeError('Invalid observed value or noise variance');
    ids.add(row.id);
    return Object.freeze({ ...operator(row, width), id: row.id, y: row.y, variance: row.variance });
  });
}
