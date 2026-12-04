/* reference.js: the posterior-greedy Bayesian reference of the netform engine, in JavaScript.

   A port of the rules in netform/agents/rule_based.py (ReferenceAgent, evidence_balance, reference_attachments),
   netform/engine/community.py (deliver / research / publication timing, deduplicated ledgers),
   netform_regimes/regimes.py (imposed ring) and netform_regimes/branch_rules.py + branch.py (late ring, assigned
   explorer, neglect bonus, and the bonus-aware reference). It does NOT reproduce the Python engine's SHA-256 outcome
   streams: worlds here are statistically the same, not draw-for-draw identical. Checked against the published
   calibration tables by tools/check_reference.mjs.

   Each lab: holds a private archive of `archive` trials of the uncertain method U; each round reads the previous
   round's posts of its sources (none in round 1), adding every attached record once; chooses the method with the
   higher expected successes this round given its ledger (ties to U), plus any bonus; runs `batch` trials; posts
   its new record (and, with forwarding, up to three most recent other U records it holds).

   Outcomes are keyed by (seed, world, lab, round, method), so two settings run on the same worlds see the same
   potential outcomes: comparisons between them are paired. */
(function (root) {
  "use strict";
  function hash(a, b, c, d, e) {           // 32-bit mix of five integers
    let h = 0x811c9dc5 ^ a;
    for (const x of [b, c, d, e]) { h = Math.imul(h ^ (x >>> 0), 0x01000193); h ^= h >>> 15; h = Math.imul(h, 0x2c1b3c6d); h ^= h >>> 12; }
    return h >>> 0;
  }
  function rng(seed) {                      // mulberry32
    let s = seed >>> 0;
    return () => { s = (s + 0x6D2B79F5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  function binom(n, p, r) {                 // exact up to 200 trials, normal approximation above
    if (n <= 200) { let s = 0; for (let i = 0; i < n; i++) if (r() < p) s++; return s; }
    const u1 = r() || 1e-12, u2 = r(), z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    return Math.max(0, Math.min(n, Math.round(n * p + z * Math.sqrt(n * p * (1 - p)))));
  }

  const DEFAULTS = {labs: 8, batch: 10, archive: 10, gap: 0.025, state: "better", rounds: 40,
    network: "universal", ringFrom: 1, reports: "forward",
    intervention: "none", from: 6, to: 15, points: 1, explorers: 1};

  /* Run one world. Returns the number of labs on U in each round (Int16Array of length rounds). */
  function runWorld(cfg, seed, w) {
    const N = cfg.labs, R = cfg.rounds, n = cfg.batch, ph = 0.5 + cfg.gap, pl = 0.5 - cfg.gap;
    const pU = cfg.state === "better" ? ph : pl, lr = Math.log(ph / pl);
    const nrec = (R + 1) * N;                               // record id = round * N + lab (round 0 = archive)
    const recU = new Uint8Array(nrec), recS = new Int32Array(nrec), recT = new Int32Array(nrec);
    const held = new Uint8Array(N * nrec), us = new Int32Array(N), ut = new Int32Array(N);
    const add = (L, id) => { const k = L * nrec + id; if (held[k]) return; held[k] = 1; if (recU[id]) { us[L] += recS[id]; ut[L] += recT[id]; } };
    for (let L = 0; L < N; L++) {
      recU[L] = 1; recT[L] = cfg.archive; recS[L] = binom(cfg.archive, pU, rng(hash(seed, w, L, 0, 7))); add(L, L);
    }
    const ring = (L) => [(L + N - 1) % N, (L + 1) % N];
    const all = (L) => { const o = []; for (let x = 0; x < N; x++) if (x !== L) o.push(x); return o; };
    let sched = Array.from({length: N}, () => []), posts = Array.from({length: N}, () => []);
    const onU = new Int16Array(R), choice = new Uint8Array(N);
    let prevU = -1;
    const bonusOn = cfg.intervention === "bonus", explorerOn = cfg.intervention === "explorer";
    for (let t = 1; t <= R; t++) {
      // delivery: last round's posts of this lab's scheduled sources
      for (let L = 0; L < N; L++) for (const s of sched[L]) for (const id of posts[s]) add(L, id);
      // research
      let fewer = -1;                                       // 1 = U was chosen by fewer labs last round, 0 = K
      if (bonusOn && t >= cfg.from && t <= cfg.to && prevU >= 0 && prevU * 2 !== N) fewer = prevU * 2 < N ? 1 : 0;
      let cnt = 0;
      for (let L = 0; L < N; L++) {
        let pick;
        if (explorerOn && L < cfg.explorers && t >= cfg.from && t <= cfg.to) pick = 1;
        else {
          const d = 2 * us[L] - ut[L];
          if (fewer < 0) pick = d >= 0 ? 1 : 0;
          else {
            const p = 1 / (1 + Math.exp(-d * lr));
            let vU = n * (p * ph + (1 - p) * pl), vK = n * 0.5;
            if (fewer === 1) vU += cfg.points; else vK += cfg.points;
            pick = vU >= vK ? 1 : 0;
          }
        }
        choice[L] = pick; cnt += pick;
      }
      onU[t - 1] = cnt; prevU = cnt;
      // experiments
      for (let L = 0; L < N; L++) {
        const id = t * N + L; recU[id] = choice[L]; recT[id] = n;
        recS[id] = binom(n, choice[L] ? pU : 0.5, rng(hash(seed, w, L, t, choice[L])));
        add(L, id);
      }
      // publication: own new record, plus (forwarding) up to three most recent other U records held,
      // by descending generated round, ties by lab; with own-only reports, the archive too in round 1
      const np = [];
      for (let L = 0; L < N; L++) {
        const cur = t * N + L, att = [cur];
        if (cfg.reports === "forward") {
          for (let r = t; r >= 0 && att.length < 4; r--) for (let x = 0; x < N && att.length < 4; x++) {
            const id = r * N + x; if (id !== cur && recU[id] && held[L * nrec + id]) att.push(id);
          }
        } else if (t === 1) att.push(L);
        np.push(att);
      }
      posts = np;
      // schedule for t + 1
      const useRing = cfg.network === "ring" || (cfg.network === "lateRing" && t + 1 >= cfg.ringFrom);
      sched = Array.from({length: N}, (_, L) => t === R ? [] : useRing ? ring(L) : all(L));
    }
    return onU;
  }

  /* Many worlds. Returns summary statistics; the better method is U when state = "better", else K. */
  function simulate(cfg0, worlds, seed = 1, opts = {}) {
    const cfg = Object.assign({}, DEFAULTS, cfg0), N = cfg.labs, R = cfg.rounds, better = cfg.state === "better";
    const curve = new Float64Array(R), finals = [];
    const hist = opts.bands ? new Int32Array(R * (N + 1)) : null;     // per round: how many worlds had k labs on the better method
    let correct = 0, wrong = 0, vanished = 0, returned = 0, share = 0;
    for (let w = 0; w < worlds; w++) {
      const u = runWorld(cfg, seed, w);
      let z = -1;
      for (let t = 0; t < R; t++) { const b = better ? u[t] : N - u[t]; curve[t] += b; share += b; if (hist) hist[t * (N + 1) + b]++; if (z < 0 && u[t] === 0) z = t; }
      const last = better ? u[R - 1] : N - u[R - 1];
      finals.push(last);
      if (last === N) correct++; else if (last === 0) wrong++;
      if (z >= 0) { vanished++; for (let t = z + 1; t < R; t++) if (u[t] > 0) { returned++; break; } }
    }
    const se = (k) => Math.sqrt(k / worlds * (1 - k / worlds) / worlds);
    let bands = null;
    if (hist) {   // share of labs on the better method at the 10th, 50th and 90th percentile of worlds, each round
      const q = (t, f) => { let acc = 0; for (let k = 0; k <= N; k++) { acc += hist[t * (N + 1) + k]; if (acc >= f * worlds) return k / N; } return 1; };
      bands = {q10: [], q50: [], q90: []};
      for (let t = 0; t < R; t++) { bands.q10.push(q(t, .1)); bands.q50.push(q(t, .5)); bands.q90.push(q(t, .9)); }
    }
    return {cfg, worlds, seed, correct: correct / worlds, wrong: wrong / worlds, split: 1 - (correct + wrong) / worlds,
      seCorrect: se(correct), seWrong: se(wrong), betterShare: share / (worlds * R * N),
      vanished: vanished / worlds, returned: returned / worlds,
      curve: Array.from(curve, (x) => x / (worlds * N)), bands};
  }

  const API = {runWorld, simulate, DEFAULTS};
  if (typeof module !== "undefined" && module.exports) module.exports = API; else root.SOIREF = API;
})(typeof globalThis !== "undefined" ? globalThis : this);
