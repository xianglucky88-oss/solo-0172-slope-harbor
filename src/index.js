export { fitIntegral } from './model/api.js';
export { linearContrast } from './posterior/contrast.js';
export { credibleBands } from './posterior/intervals.js';
export { drawPosterior } from './posterior/draw.js';
export { regionContrast } from './posterior/region-contrast.js';
export { drawRegions } from './posterior/region-draw.js';
export { regionBatch, consolidateRectangles } from './integral/region-batch-api.js';
export { assembleRegions } from './integral/region-batch.js';
export { withinTolerance, alignByRegion, reviewPrecision, tierShifts } from './integral/precision-audit.js';
