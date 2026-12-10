export function displacement(x, y, precision) {
  let squaredDistance = 0;
  const projected = x.map((value, i) => {
    const delta = value - y[i];
    const scaled = delta * precision[i];
    squaredDistance += scaled * delta;
    return scaled;
  });
  return { projected, squaredDistance };
}
