// Default CredGuard parameters (paper Table 6) in fixed point, SCALE = 10_000.
// Must match configs/default.yaml -> system.credguard.
const SCALE = 10000;
const fp = (x) => Math.round(x * SCALE);

function defaultParams(over = {}) {
  const p = { lambda: 0.98, rho: 2.0, rMax: 0.95, rhoV: 1.0, h: 5.0, kappa: 0.05, cusumEnabled: true, ...over };
  return {
    lambda: fp(p.lambda), rho: fp(p.rho), rMax: fp(p.rMax), rhoV: fp(p.rhoV),
    h: fp(p.h), kappa: fp(p.kappa), cusumEnabled: p.cusumEnabled,
  };
}

module.exports = { SCALE, fp, defaultParams };
