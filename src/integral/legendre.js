const positiveHalf = new Map([
  [2, [[0.5773502691896257, 1]]],
  [4, [[0.3399810435848563, 0.6521451548625461], [0.8611363115940526, 0.3478548451374538]]],
  [8, [[0.1834346424956498, 0.362683783378362], [0.525532409916329, 0.3137066458778873], [0.7966664774136267, 0.2223810344533745], [0.9602898564975363, 0.1012285362903763]]],
]);

export function quadratureRule(order) {
  if (!positiveHalf.has(order)) throw new RangeError('Supported quadrature orders are 2, 4 and 8');
  return positiveHalf.get(order).flatMap(([x, weight]) => [{ unit: (1 - x) / 2, weight: weight / 2 }, { unit: (1 + x) / 2, weight: weight / 2 }]);
}
