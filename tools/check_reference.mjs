// Check docs/assets/reference.js against the Python engine's published calibration tables
// (netform_regimes/CALIBRATION_RESULTS_2026-11-19.md, tie rule U, 10,000 worlds per cell, standard errors <= 0.5 points).
// Usage: node tools/check_reference.mjs
import {createRequire} from "module";
const require = createRequire(import.meta.url);
const REF = require("../docs/assets/reference.js");
const W = 10000;
const cases = [   // [label, cfg, published wrong unanimity %, correct unanimity %]
  ["universal, batch 10, round 40", {network: "universal", reports: "own", rounds: 40}, 43.0, 57.0],
  ["ring, own reports, batch 10, round 20", {network: "ring", reports: "own", rounds: 20}, 11.0, 28.3],
  ["ring, own reports, batch 10, round 40", {network: "ring", reports: "own", rounds: 40}, 11.9, 44.0],
  ["ring, own reports, batch 10, round 80", {network: "ring", reports: "own", rounds: 80}, 12.1, 65.6],
  ["ring, forwarding, batch 10, round 20", {network: "ring", reports: "forward", rounds: 20}, 17.1, 64.2],
  ["ring, forwarding, batch 10, round 40", {network: "ring", reports: "forward", rounds: 40}, 17.7, 76.5],
  ["ring, forwarding, batch 5, round 40", {network: "ring", reports: "forward", rounds: 40, batch: 5}, 24.3, 60.8],
  ["universal, batch 2, round 40", {network: "universal", reports: "own", rounds: 40, batch: 2}, 53.2, 46.8],
];
let bad = 0;
for (const [label, cfg, w, c] of cases) {
  const r = REF.simulate(cfg, W, 7);
  const dw = r.wrong * 100 - w, dc = r.correct * 100 - c;
  const ok = Math.abs(dw) < 2.0 && Math.abs(dc) < 2.0;   // two independent samples: SE of the difference ~0.7 points
  if (!ok) bad++;
  console.log(`${ok ? "ok  " : "FAIL"} ${label.padEnd(40)} wrong ${(r.wrong * 100).toFixed(1)} vs ${w}  correct ${(r.correct * 100).toFixed(1)} vs ${c}`);
}
console.log(bad ? `${bad} case(s) outside 2 points` : "all cases within 2 points of the published calibration");
process.exit(bad ? 1 : 0);
