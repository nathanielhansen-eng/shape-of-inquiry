/* Node tests for the replay reducer. Run: node netform/tests/test_reducer.js
   Covers replay acceptance criteria 2, 3, 4 (ordering by phase only), 5 and 6 (cue determinism). */
const fs = require("fs"), path = require("path"), assert = require("assert"), crypto = require("crypto");
const R = require("../viewer/reducer.js");
const root = path.join(__dirname, "..", "fixtures", "export");
let checks = 0;
const pendingSeen = { none: 0, pending: 0, pendingWithU: 0, done: 0, zero: 0, neverChosen: 0 };
const ok = (c, m) => { assert.ok(c, m); checks++; };
const eq = (a, b, m) => { assert.deepStrictEqual(a, b, m); checks++; };

// sha256 implementation agrees with Node's
for (const s of ["", "abc", "é".repeat(1000), "x".repeat(55), "x".repeat(56), "x".repeat(64), "x".repeat(119), "x".repeat(120)])
  eq(R.sha256hex(s), crypto.createHash("sha256").update(s, "utf8").digest("hex"), "sha256 " + s.length);

const dirs = fs.readdirSync(root).filter(d => fs.existsSync(path.join(root, d, "manifest.json"))).sort();
ok(dirs.length >= 7, "seven exported fixture runs");
for (const d of dirs) {
  const manifest = JSON.parse(fs.readFileSync(path.join(root, d, "manifest.json"), "utf8"));
  const text = fs.readFileSync(path.join(root, d, "events.jsonl"), "utf8");
  const res = R.loadRun(manifest, text);
  ok(res.ok, d + " loads: " + res.errors.join("; "));
  const run = res.run, n = run.steps.length;

  // malformed bundles are refused, not repaired
  ok(!R.loadRun(manifest, text.replace('"successes":', '"successes": ')).ok, "tampered log refused");
  ok(!R.loadRun(Object.assign({}, manifest, { labs: manifest.labs.slice(1) }), text).ok, "short roster refused");
  ok(!R.loadRun(Object.assign({}, manifest, { data_kind: "real" }), text).ok, "unknown data kind refused");

  // scrubbing == stepping == replay from event zero, at every step, in a scrambled visiting order
  const linear = []; { const s = R.initState(run); for (let i = 0; i < n; i++) { R.applyStep(run, s, i); linear.push(JSON.stringify(s)); } }
  const order = [...Array(n).keys()].sort((a, b) => (R.hash32("o" + a) - R.hash32("o" + b)));
  for (const i of order) eq(JSON.stringify(R.stateAt(run, i)), linear[i], d + " scrub to step " + i);
  for (const i of [0, 1, n >> 1, n - 1]) eq(JSON.stringify(R.stateLinear(run, i)), linear[i], d + " from zero " + i);
  for (const k of Object.keys(run.snapshots)) eq(run.snapshots[k], linear[k], d + " snapshot " + k);

  // the display state agrees with the engine's own round summaries
  const rc = run.events.filter(e => e.type === "round_completed");
  for (const e of rc) {
    const s = JSON.parse(linear[run.stepAt[e.round + ":schedule"]]), sum = R.summary(run, s), p = e.payload;
    eq(sum.choices, p.choices, d + " choices r" + e.round);
    eq(sum.reading, Object.fromEntries(run.labs.map(l => [l, [...p.reading_adjacency[l]].sort()])), d + " reading r" + e.round);
    eq(sum.delivery, Object.fromEntries(run.labs.map(l => [l, [...p.delivery_adjacency[l]].sort()])), d + " delivery r" + e.round);
    eq(sum.scores, p.scores, d + " scores r" + e.round);
    eq(sum.ledger, p.ledger_sizes, d + " distinct records r" + e.round);
    eq(s.history[e.round].u, p.u_investigators, d + " U count r" + e.round);
  }

  for (let i = 0; i < n; i++) {
    const s = JSON.parse(linear[i]), st = run.steps[i], edges = R.edges(run, s);
    // pending selections are never shown as delivered; they exist only between schedule and the next delivery
    for (const e of edges) if (e.kind === "scheduled") { ok(st.phase === "schedule", "scheduled edges only in the schedule phase"); ok(e.records.length === 0 && !e.post, "nothing delivered on a pending feed"); }
    // no future information: a lab's shown choice is never from a later round, and nothing of this round's research shows before it
    for (const id of run.labs) { const c = s.labs[id].choice; if (c) ok(c.round <= st.round, "no future choice"); if (c && (st.phase === "delivery")) ok(c.round < st.round, "delivery frame shows last round's choice"); }
    // cues are a pure function of the step
    eq(R.cues(run, s, null), R.cues(run, JSON.parse(linear[i]), null), "cue plan repeats");
    const plan = R.cues(run, s, null);
    ok(plan.cues.length <= R.VOICE_LIMIT, "voice limit");
    for (const c of plan.cues) { if (c.kind === "record") { eq(c.motif, R.motif(c.record), "motif fixed by record id"); } if (c.kind === "experiment") ok(st.phase === "experiment"); if (c.kind === "link") ok(st.phase === "schedule"); if (c.kind === "post" || c.kind === "record") ok(st.phase === "delivery"); }
    // a duplicate arrival is a quiet repeat, never a new-record cue; unique counts ignore repeats
    if (st.phase === "delivery") for (const k of Object.keys(s.deliveredNow)) for (const r of s.deliveredNow[k].records) {
      const c = plan.grouped ? null : plan.cues.find(x => x.kind === "record" && x.record === r.id && x.from + ">" + x.to === k);
      if (c) eq(c.repeat, r.arrival !== "first", "repeat flag");
    }
    ok(R.annotations(run, s).every(a => !/caus|trust|leader|understood|because/i.test(a)), "annotations stay factual");
    // finding 6: evidence production is pending until the experiments have run; a zero is boxed only for a completed round
    for (let t = 1; t <= run.lastRound; t++) {
      const cell = R.evidenceCell(run, s, t), h = s.history[t];
      const phaseIdx = R.PHASES.indexOf(st.phase), isCur = t === st.round && st.phase !== "terminal";
      if (t > st.round || (isCur && phaseIdx < 1)) { eq(cell.status, "none", d + " r" + t + " not chosen yet at " + st.phase); pendingSeen.none++; }
      else if (isCur && phaseIdx === 1) {
        // research frame: choices are in, no experiment has run. Never a count, never a boxed zero.
        if (h && h.chosen) { eq(cell, { status: "pending", value: null, zero: false }, d + " r" + t + " pending in research"); pendingSeen.pending++;
          if (h.u > 0) pendingSeen.pendingWithU++; } else eq(cell.status, "none");
      } else if (h && h.chosen) {
        eq(cell.status, "done", d + " r" + t + " done at " + st.phase); eq(cell.value, h.generatedU); eq(cell.zero, h.u === 0, "boxed zero only when no lab ran U");
        eq(cell.value, h.u, "one informative record per lab that ran U"); pendingSeen.done++; if (cell.zero) pendingSeen.zero++;
      } else { eq(cell.status, "none", d + " r" + t + " research never completed"); pendingSeen.neverChosen++; }
    }
  }
  // distinct-record counts never count a repeat: compare with a direct count of first acquisitions
  { const s = JSON.parse(linear[n - 1]); for (const id of run.labs) eq(s.labs[id].ledgerCount, Object.keys(s.labs[id].ledger).length, "one observation per record"); }

  // the final network is the one that supplied the last round, not the empty terminal schedule
  if (manifest.status === "complete") {
    const s = JSON.parse(linear[n - 1]), last = rc[rc.length - 1].payload;
    const edgesEnd = R.edges(run, s).filter(e => e.kind !== "scheduled").length;
    eq(edgesEnd, Object.values(last.reading_adjacency).reduce((a, v) => a + v.length, 0), d + " final graph kept");
    ok(R.edges(run, s).every(e => e.kind !== "scheduled"), "no scheduled edges after the final round");
    ok(s.terminal && s.terminal.type === "run_completed");
  } else {
    const s = JSON.parse(linear[n - 1]);
    ok(s.terminal.type === "run_incomplete" && Object.values(s.labs).some(l => l.failed), d + " failure is marked on the lab");
    ok(R.annotations(run, s)[0].includes("not a scientific outcome"));
  }
}
// every case of finding 6 actually occurred somewhere in the fixtures, including a research phase that never completed
for (const k of Object.keys(pendingSeen)) ok(pendingSeen[k] > 0, "timeline case seen: " + k);
console.log("reducer tests passed: " + checks + " checks over " + dirs.length + " runs");
