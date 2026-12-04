/* Node tests for the block-comparison replay (Shape of Inquiry, spec section 12; acceptance 2, 16, 20).
   Run: node netform/tests/test_study_replay.js   (after `python -m netform.runner.study fixtures` and the study export) */
const fs = require("fs"), path = require("path"), assert = require("assert");
const R = require("../viewer/reducer.js");
const file = path.join(__dirname, "..", "study", "fixtures", "export", "bundle.json");
const bundle = JSON.parse(fs.readFileSync(file, "utf8"));
let checks = 0;
const ok = (c, m) => { assert.ok(c, m); checks++; };
const eq = (a, b, m) => { assert.deepStrictEqual(a, b, m); checks++; };
const MATRIX = ["cell-a", "cell-b", "cell-c", "cell-d"];

ok(bundle.blocks.length === 4 && bundle.study.scheduled_communities === 16, "every scheduled community is indexed");
const loaded = bundle.runs.map(r => { const res = R.loadRun(r.manifest, r.events); ok(res.ok, res.errors.join("; ")); return res.run; });
const seen = { missing: 0, incomplete: 0, complete: 0, imposed: 0, retrospective: 0, earlyStop: 0 };

// the featured block follows the fixed rule
const whole = bundle.blocks.findIndex(b => MATRIX.every(c => b.cells[c].status === "complete"));
eq(bundle.default_block, whole, "featured block = lowest-numbered complete block");

for (const b of bundle.blocks) {
  const panels = MATRIX.map(cid => ({ cid, info: b.cells[cid], run: b.cells[cid].run === undefined ? null : loaded[b.cells[cid].run] }));
  for (const p of panels) {
    if (!p.run) { seen.missing++; ok(typeof p.info.missing === "string" && p.info.missing.length > 0, "a missing partner says why"); ok(p.info.run === undefined, "and has no substitute trajectory"); continue; }
    const m = p.run.manifest;
    eq([m.study.block_id, m.study.cell_id, m.task.actual_state], [b.block_id, p.cid, b.true_state], "panel holds its own block, cell and state");
    eq(m.task.delta, p.info.delta, "panel delta is the cell's");
    eq(m.condition, p.info.policy, "panel policy is the cell's");
    m.status === "complete" ? seen.complete++ : seen.incomplete++;
  }
  const live = panels.filter(p => p.run);
  // corresponding labs: same seats, same families, same label mapping across the cells of a block
  for (const p of live.slice(1)) { eq(p.run.fam, live[0].run.fam, "same model seats across a block"); eq([p.run.uLabel, p.run.kLabel], [live[0].run.uLabel, live[0].run.kLabel], "same label mapping across a block"); }
  // record identity is scoped by execution: equal local IDs in two panels are different keys
  if (live.length > 1) { const id = live[0].run.events.find(e => e.type === "archive_generated").payload.record.record_id;
    ok(live[1].run.events.some(e => e.type === "archive_generated" && e.payload.record.record_id === id), "the same local record ID does occur in two panels");
    ok(R.recordKey(live[0].run, id) !== R.recordKey(live[1].run, id), "and its scoped keys differ"); }

  const clock = R.canonicalClock(live[0].run.T);
  eq(clock.steps.length, 2 + 5 * live[0].run.T, "shared clock: setup, five phases per round, end");
  const single = live.map(p => { const s = R.initState(p.run), out = []; for (let i = 0; i < p.run.steps.length; i++) { R.applyStep(p.run, s, i); out.push(JSON.stringify(s)); } return out; });
  // visit the shared clock in a scrambled order: every panel must equal its own single-run state at that phase
  const order = [...Array(clock.steps.length).keys()].sort((x, y) => R.hash32("b" + x) - R.hash32("b" + y));
  for (const i of order) {
    const cs = clock.steps[i];
    live.forEach((p, k) => {
      const step = R.panelStep(p.run, cs.round, cs.phase), st = p.run.steps[step];
      const s = R.stateAt(p.run, step);
      eq(JSON.stringify(s), single[k][step], b.block_id + " " + p.cid + " at shared step " + i);
      if (st.phase !== "terminal") eq([st.round, st.phase], [cs.round, cs.phase], "a panel that has this phase shows this phase");
      else if (cs.phase !== "terminal") { seen.earlyStop++; ok(p.run.manifest.status !== "complete", "only a run that stopped early stays at its end"); }
      // panel states are independent objects
      live.forEach((q, j) => { if (j !== k) ok(R.stateAt(q.run, R.panelStep(q.run, cs.round, cs.phase)) !== s, "no shared state object"); });
      const notes = R.annotations(p.run, s);
      if (st.phase !== "terminal") ok(notes.every(a => !/retrospective/i.test(a)), "no retrospective note during playback");
      else if (notes.some(a => /retrospective/i.test(a))) seen.retrospective++;
      if (p.run.manifest.condition === "universal_reading") {
        const edges = R.edges(p.run, s).filter(e => e.kind !== "scheduled").length;
        if (st.phase !== "terminal" && st.round === 1) eq(edges, 0, "universal: nothing is delivered in round one");
        if (st.round >= 2 && st.phase !== "terminal") eq(edges, 56, "universal: all seven feeds reach every lab from round two");
        if (st.phase === "schedule" && st.round < p.run.T && s.scheduled) { ok(s.scheduled.mode === "imposed", "universal schedule is labelled imposed"); ok(notes.some(a => /imposed, not chosen/.test(a))); seen.imposed++; }
        if (st.phase === "terminal" && p.run.manifest.status === "complete") { eq(edges, 56, "universal: the round-20 network survives the empty final schedule"); ok(R.edges(p.run, s).every(e => e.kind !== "scheduled")); }
      } else if (st.phase === "schedule" && st.round < p.run.T && s.scheduled) ok(s.scheduled.mode === "chosen", "chosen schedule is labelled chosen");
      // a run that stopped before its scheduling phase has nothing scheduled, and shows nothing as scheduled
      if (st.phase === "schedule" && !s.scheduled) ok(p.run.manifest.status !== "complete", "only a stopped run has no schedule in a schedule phase");
      const perf = R.performance(p.run, s);
      ok(perf.onBetter === null || (perf.onBetter >= 0 && perf.onBetter <= 8), "performance count in range");
      // the convergence chart's series: only rounds whose choices are all made, and it agrees with the panel's count
      const ser = R.convergenceSeries(p.run, s);
      eq(ser.length, p.run.T, "one convergence entry per round");
      ok(ser.every((v, i) => v === null ? true : (v >= 0 && v <= 1 && i + 1 <= s.round)), "convergence is drawn only up to the play head");
      if (perf.chosen === 8 && s.round >= 1) eq(ser[s.round - 1], perf.onBetter / 8, "convergence agrees with the panel count");
      eq(perf.better, p.run.manifest.task.actual_state === "better" ? p.run.uLabel : p.run.kLabel, "the better method follows the true state");
    });
  }
  // sustained-correct: reversions, wrong unanimity and incomplete trajectories
  live.forEach((p, k) => { const s = JSON.parse(single[k][single[k].length - 1]), sc = R.sustainedCorrect(p.run, s);
    const rounds = Object.keys(s.history).length, T = p.run.T;
    if (p.run.manifest.status !== "complete" && rounds < T) ok(!sc.known, "an incomplete trajectory has no sustained-correct round");
    if (sc.known && sc.round !== null) { for (let t = sc.round; t <= T; t++) ok(p.run.labs.every(id => s.history[t].choices[id] === sc.better), "correct from that round on");
      if (sc.round > 1) ok(!p.run.labs.every(id => s.history[sc.round - 1].choices[id] === sc.better), "and not before it"); }
    if (sc.known && sc.round === null) ok(!p.run.labs.every(id => s.history[T].choices[id] === sc.better), "no round when the end is not unanimously correct"); });
}
for (const k of Object.keys(seen)) ok(seen[k] > 0, "case covered by the fixtures: " + k);
// convergence-chart cursor: it follows the shared clock, also when the inspected community stopped early
{
  const stopped = bundle.blocks.map(b => MATRIX.map(c => b.cells[c]).filter(c => c.run !== undefined).map(c => loaded[c.run]))
    .map(ps => ({ ps, early: ps.filter(r => r.manifest.status !== "complete" && r.lastRound < r.T) })).find(x => x.early.length && x.ps.length > x.early.length);
  ok(!!stopped, "the fixtures hold a block with a community that stopped early beside complete ones");
  const clock = R.canonicalClock(stopped.ps[0].T), end = clock.steps.length - 1, early = stopped.early[0];
  eq(R.playheadRound(clock, end), clock.T, "at the end the shared play head is at the last round");
  eq(R.playheadRound(clock, 0), 0, "no play head round during setup");
  const sEarly = R.stateAt(early, R.panelStep(early, clock.steps[end].round, clock.steps[end].phase));
  ok(sEarly.round < clock.T, "the stopped community's own state stays at its stopping round");
  ok(R.playheadRound(clock, end) !== sEarly.round, "so the cursor must not be taken from the inspected community's state");
  // the play head is a function of the clock alone: whichever community is inspected, it is the same
  stopped.ps.forEach(r => { for (let i = 0; i <= end; i += 7) eq(R.playheadRound(clock, i), clock.steps[i].round, "play head is independent of the inspected community"); });
  // and the stopped community's line still ends where its choices end
  const ser = R.convergenceSeries(early, sEarly);
  ok(ser.slice(sEarly.round).every(v => v === null), "a stopped community's line is not extended past its last round");
  ok(ser.filter(v => v !== null).length <= sEarly.round, "only observed rounds are plotted");
}

// hand-built trajectories for the sustained-correct rule
{ const run = loaded[0], good = R.betterLabel(run), bad = good === "Method A" ? "Method B" : "Method A";
  const mk = rows => ({ history: Object.fromEntries(rows.map((r, i) => [i + 1, { chosen: 8, choices: Object.fromEntries(run.labs.map((id, j) => [id, r === "g" ? good : r === "b" ? bad : (j ? good : bad)])) }])) });
  const T = run.T, fill = (pre) => pre.concat(Array(T - pre.length).fill("g"));
  eq(R.sustainedCorrect(run, mk(fill([]))).round, 1, "correct from the start");
  eq(R.sustainedCorrect(run, mk(fill(["g", "g", "m", "b"]))).round, 5, "a reversion resets it");
  eq(R.sustainedCorrect(run, mk(Array(T).fill("b"))).round, null, "unanimous on the wrong method");
  eq(R.sustainedCorrect(run, mk(Array(T - 1).fill("g").concat(["m"]))).round, null, "not unanimous at the end");
  eq(R.sustainedCorrect(run, mk(Array(T - 3).fill("g"))).known, false, "incomplete trajectory"); }
console.log("study replay tests passed: " + checks + " checks over " + bundle.blocks.length + " blocks, " + loaded.length + " runs");
