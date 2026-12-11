// Symbol under which the fitted facade stores its underlying GP system. Using a symbol
// keeps the internal system out of the normal public property surface while still letting
// the integral/posterior helpers accept either the raw system or the fitIntegral facade.
export const SYSTEM_HANDLE = Symbol('slope-harbor.system');

export function unpackSystem(input) {
  if (input && typeof input === 'object' && input[SYSTEM_HANDLE]) return input[SYSTEM_HANDLE];
  return input;
}
