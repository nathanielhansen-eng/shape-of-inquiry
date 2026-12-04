/* reducer.js: the replay's deterministic event reducer (spec sections 12-14).

   One pure module, used by the browser page and by the Node tests. The viewer never changes an
   experiment: it folds a validated event log into a display state. The state reached by
   scrubbing equals the state reached by stepping, because both are the same fold.

   A "step" is one phase of one round: step 0 is setup, then for each round
   delivery -> research -> experiment -> publication -> schedule, then a terminal step.
   Events inside one step are concurrent; their serialized order carries no meaning. */
(function (root) {
  "use strict";
  var SCHEMA = "research-network-replay/1.0";
  var PHASES = ["delivery", "research", "experiment", "publication", "schedule"];
  var DATA_KINDS = ["recorded_agent_run", "computational_baseline", "synthetic_fixture"];
  var TERMINAL = { run_completed: 1, run_incomplete: 1 };

  /* ---- sha256 (synchronous, so a bundle can be verified offline and under file://) ---- */
  var K = [], H0 = [];
  (function () {
    var n = 2, i = 0;
    while (i < 64) {
      var prime = true;
      for (var d = 2; d * d <= n; d++) if (n % d === 0) { prime = false; break; }
      if (prime) {
        if (i < 8) H0[i] = (Math.pow(n, 1 / 2) % 1) * 4294967296 | 0;
        K[i++] = (Math.pow(n, 1 / 3) % 1) * 4294967296 | 0;
      }
      n++;
    }
  })();
  function sha256hex(str) {
    var bytes = new TextEncoder().encode(str), len = bytes.length;
    var total = ((len + 9 + 63) >> 6) << 6, buf = new Uint8Array(total);
    buf.set(bytes); buf[len] = 0x80;
    var dv = new DataView(buf.buffer);
    dv.setUint32(total - 8, Math.floor(len / 536870912)); dv.setUint32(total - 4, (len * 8) >>> 0);
    var h = H0.slice(), w = new Int32Array(64);
    for (var off = 0; off < total; off += 64) {
      for (var i = 0; i < 16; i++) w[i] = dv.getInt32(off + i * 4);
      for (i = 16; i < 64; i++) {
        var a = w[i - 15], b = w[i - 2];
        w[i] = (w[i - 16] + ((a >>> 7 | a << 25) ^ (a >>> 18 | a << 14) ^ (a >>> 3)) + w[i - 7]
          + ((b >>> 17 | b << 15) ^ (b >>> 19 | b << 13) ^ (b >>> 10))) | 0;
      }
      var A = h[0], B = h[1], C = h[2], D = h[3], E = h[4], F = h[5], G = h[6], Hh = h[7];
      for (i = 0; i < 64; i++) {
        var t1 = (Hh + ((E >>> 6 | E << 26) ^ (E >>> 11 | E << 21) ^ (E >>> 25 | E << 7)) + ((E & F) ^ (~E & G)) + K[i] + w[i]) | 0;
        var t2 = (((A >>> 2 | A << 30) ^ (A >>> 13 | A << 19) ^ (A >>> 22 | A << 10)) + ((A & B) ^ (A & C) ^ (B & C))) | 0;
        Hh = G; G = F; F = E; E = (D + t1) | 0; D = C; C = B; B = A; A = (t1 + t2) | 0;
      }
      h[0] = (h[0] + A) | 0; h[1] = (h[1] + B) | 0; h[2] = (h[2] + C) | 0; h[3] = (h[3] + D) | 0;
      h[4] = (h[4] + E) | 0; h[5] = (h[5] + F) | 0; h[6] = (h[6] + G) | 0; h[7] = (h[7] + Hh) | 0;
    }
    return h.map(function (x) { return ("00000000" + (x >>> 0).toString(16)).slice(-8); }).join("");
  }
  function hash32(s) { var h = 2166136261; for (var i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); } return h >>> 0; }

  /* ---- loading: verify, never repair ---- */
  function loadRun(manifest, eventsText) {
    var errors = [];
    var need = ["schema_version", "run_id", "data_kind", "condition", "status", "rounds", "labs", "task", "events_sha256", "event_count"];
    need.forEach(function (k) { if (!manifest || manifest[k] === undefined) errors.push("manifest is missing " + k); });
    if (errors.length) return { ok: false, errors: errors };
    if (manifest.schema_version !== SCHEMA) errors.push("unknown schema version " + manifest.schema_version);
    if (DATA_KINDS.indexOf(manifest.data_kind) < 0) errors.push("unknown data_kind " + manifest.data_kind);
    if (!Array.isArray(manifest.labs) || manifest.labs.length !== 8) errors.push("the roster must list eight labs");
    if (sha256hex(eventsText) !== manifest.events_sha256) errors.push("the event log does not match the manifest hash");
    if (errors.length) return { ok: false, errors: errors };
    var events;
    try { events = eventsText.split("\n").filter(Boolean).map(function (l) { return JSON.parse(l); }); }
    catch (e) { return { ok: false, errors: ["the event log is not valid JSON lines"] }; }
    if (events.length !== manifest.event_count) errors.push("event count differs from the manifest");
    var T = manifest.rounds, ids = {};
    for (var i = 0; i < events.length && errors.length < 5; i++) {
      var e = events[i];
      if (e.schema_version !== SCHEMA || e.run_id !== manifest.run_id || e.sequence !== i || !e.type || !e.payload
        || typeof e.round !== "number" || e.round < 0 || e.round > T || ids[e.event_id]) errors.push("malformed event at position " + i);
      ids[e.event_id] = 1;
    }
    if (!events.length || events[0].type !== "run_started") errors.push("the log does not start with run_started");
    if (!events.length || !TERMINAL[events[events.length - 1].type]) errors.push("the log has no terminal event");
    if (errors.length) return { ok: false, errors: errors };

    var labs = manifest.labs.map(function (l) { return l.id; });
    var lastRound = 0;
    events.forEach(function (e) { if (!TERMINAL[e.type] && e.round > lastRound) lastRound = e.round; });
    var steps = [{ round: 0, phase: "setup", events: [] }], at = {};
    for (var t = 1; t <= lastRound; t++) PHASES.forEach(function (ph) { at[t + ":" + ph] = steps.length; steps.push({ round: t, phase: ph, events: [] }); });
    steps.push({ round: lastRound, phase: "terminal", events: [] });
    events.forEach(function (e, idx) {
      var s = e.phase === "setup" ? 0 : TERMINAL[e.type] ? steps.length - 1 : at[e.round + ":" + e.phase];
      if (s === undefined) errors.push("event " + idx + " has no place in the schedule"); else steps[s].events.push(idx);
    });
    if (errors.length) return { ok: false, errors: errors };
    var families = [];
    manifest.labs.forEach(function (l) { if (families.indexOf(l.model_family) < 0) families.push(l.model_family); });
    families.sort();
    var fam = {};
    manifest.labs.forEach(function (l) { fam[l.id] = l.model_family; });
    var map = events[0].payload.label_mapping;
    return { ok: true, errors: [], run: { manifest: manifest, events: events, labs: labs, T: T, lastRound: lastRound, steps: steps,
      stepAt: at, families: families, fam: fam, uLabel: map.U, kLabel: map.K, window: (events[0].payload.protocol || {}).window || 5,
      batch: manifest.task.batch_size, snapshots: {} } };
  }

  /* ---- the fold ---- */
  function initState(run) {
    var labs = {};
    run.labs.forEach(function (id) { labs[id] = { choice: null, score: 0, own: [], ledger: {}, ledgerCount: 0, notebook: "", notebookRound: 0, lastPost: null, result: null, failed: null, flag: null }; });
    var active = {};
    run.labs.forEach(function (id) { active[id] = []; });
    return { step: -1, round: 0, phase: "setup", labs: labs, active: active, deliveredNow: {}, scheduled: null, history: {}, posts: {}, records: {}, failures: [], repaired: 0, terminal: null, cost: 0 };
  }
  function hist(s, t) {
    if (!s.history[t]) s.history[t] = { choices: {}, u: 0, chosen: 0, generatedU: 0, generated: 0, publishedOriginal: 0, publishedForwarded: 0, firstArrivals: 0, repeatArrivals: 0, deliveries: [], emptyDeliveries: 0, edges: 0, arrivalsByRecord: {}, complete: false };
    return s.history[t];
  }
  function applyStep(run, s, i) {
    var step = run.steps[i];
    s.step = i; s.round = step.round; s.phase = step.phase;
    if (step.phase === "delivery") {
      // the sources chosen at the end of the last round become this round's reading network
      run.labs.forEach(function (id) { s.active[id] = s.scheduled ? (s.scheduled.sel[id] || []).slice() : []; s.labs[id].flag = null; });
      s.scheduled = null; s.deliveredNow = {};
      var h0 = hist(s, step.round);
      run.labs.forEach(function (id) { h0.edges += s.active[id].length; });
    }
    for (var n = 0; n < step.events.length; n++) {
      var e = run.events[step.events[n]], p = e.payload, t = e.round, L, h;
      switch (e.type) {
        case "archive_generated":
          s.records[p.record.record_id] = Object.assign({ paths: [] }, p.record);
          L = s.labs[p.owner]; L.own.push(p.record.record_id); L.ledger[p.record.record_id] = { round: 0, from: [] }; L.ledgerCount++;
          break;
        case "post_delivered":
          s.deliveredNow[p.source + ">" + p.receiver] = { post: p.post_id, empty: p.empty, records: [] };
          h = hist(s, t); if (p.empty) h.emptyDeliveries++; else h.deliveries.push(p.source + ">" + p.receiver);
          break;
        case "record_delivered":
          s.deliveredNow[p.immediate_sender + ">" + p.receiver].records.push({ id: p.record_id, arrival: p.arrival, tied: p.tied_first_arrivals || 1 });
          s.records[p.record_id].paths.push({ from: p.immediate_sender, to: p.receiver, round: t, post: p.post_id, arrival: p.arrival, tied: p.tied_first_arrivals || 1 });
          L = s.labs[p.receiver]; h = hist(s, t);
          if (p.arrival === "first") {
            if (!L.ledger[p.record_id]) { L.ledger[p.record_id] = { round: t, from: [p.immediate_sender] }; L.ledgerCount++; h.firstArrivals++; h.arrivalsByRecord[p.record_id] = (h.arrivalsByRecord[p.record_id] || 0) + 1; }
            else L.ledger[p.record_id].from.push(p.immediate_sender);   // a tie: same phase, another route
          } else h.repeatArrivals++;
          break;
        case "experiment_chosen":
          s.labs[p.lab].choice = { label: p.displayed_method, round: t };
          h = hist(s, t); h.choices[p.lab] = p.displayed_method; h.chosen++; if (p.internal_method === "U") h.u++;
          break;
        case "experiment_completed":
          s.records[p.record.record_id] = Object.assign({ paths: [] }, p.record);
          L = s.labs[p.record.origin_lab]; L.own.push(p.record.record_id); L.ledger[p.record.record_id] = { round: t, from: [] }; L.ledgerCount++;
          L.score = p.cumulative_score; L.result = { id: p.record.record_id, successes: p.record.successes, trials: p.record.trials, label: p.record.displayed_method, round: t };
          h = hist(s, t); h.generated++; if (p.record.displayed_method === run.uLabel) h.generatedU++;
          break;
        case "post_published":
          s.posts[p.post_id] = { author: p.author, round: p.round, body: p.body, att: p.attachment_ids, kinds: p.attachment_kinds || {}, empty: p.empty };
          s.labs[p.author].lastPost = p.post_id; h = hist(s, t);
          p.attachment_ids.forEach(function (a) { if ((p.attachment_kinds || {})[a] === "forwarded") h.publishedForwarded++; else h.publishedOriginal++; });
          break;
        case "notebook_updated": s.labs[p.lab].notebook = p.text; s.labs[p.lab].notebookRound = t; break;
        case "sources_selected":
          if (!s.scheduled) s.scheduled = { effective: p.effective_round, final: !!p.final_round, sel: {}, added: {}, randomized: !!p.randomized,
            mode: p.selection_mode || (p.randomized ? "random" : "chosen") };
          s.scheduled.sel[p.receiver] = p.source_ids.slice();
          s.scheduled.added[p.receiver] = p.source_ids.filter(function (x) { return s.active[p.receiver].indexOf(x) < 0; });
          break;
        case "round_completed": hist(s, t).complete = true; break;
        case "request_failed":
          s.failures.push({ lab: p.lab, round: t, phase: p.request_phase, category: p.error_category, attempt: p.attempt, charge: p.charge_status || null });
          s.labs[p.lab].flag = { round: t, phase: p.request_phase, category: p.error_category };
          break;
        case "request_repaired": s.repaired++; break;
        case "usage_recorded": s.cost += p.billed_estimate_usd || 0; break;
        case "run_completed": s.terminal = Object.assign({ type: e.type }, p); break;
        case "run_incomplete":
          s.terminal = Object.assign({ type: e.type }, p);
          (p.failed_labs || []).forEach(function (id) { s.labs[id].failed = { round: p.failed_round, phase: p.failed_phase, category: p.category }; });
          break;
        default: break;   // input_committed and run_started carry nothing the display state needs
      }
    }
    return s;
  }
  function clone(x) { return JSON.parse(JSON.stringify(x)); }
  function stateLinear(run, i) { var s = initState(run); for (var k = 0; k <= i; k++) applyStep(run, s, k); return s; }
  /* scrubbing: start from the nearest stored snapshot at or before i. Snapshots are only a cache
     of the same fold; the tests check them against a replay from event zero. */
  function stateAt(run, i) {
    var k = i; while (k >= 0 && !run.snapshots[k]) k--;
    var s = k >= 0 ? JSON.parse(run.snapshots[k]) : initState(run);
    for (var j = k + 1; j <= i; j++) { applyStep(run, s, j); if (j % 5 === 0 && !run.snapshots[j]) run.snapshots[j] = JSON.stringify(s); }
    return s;
  }

  /* ---- derived views (pure functions of a state) ---- */
  function readers(run, s) { var r = {}; run.labs.forEach(function (id) { r[id] = 0; }); run.labs.forEach(function (id) { s.active[id].forEach(function (src) { r[src]++; }); }); return r; }
  function trailingWeights(run, s) {      // actual non-empty deliveries in rounds max(1, t-window+1) .. t
    var w = {}, t = s.round;
    for (var r = Math.max(1, t - run.window + 1); r <= t; r++) if (s.history[r]) s.history[r].deliveries.forEach(function (k) { w[k] = (w[k] || 0) + 1; });
    return w;
  }
  function edges(run, s) {
    var out = [];
    run.labs.forEach(function (recv) {
      s.active[recv].forEach(function (src) {
        var d = s.deliveredNow[src + ">" + recv];
        out.push({ from: src, to: recv, kind: d && !d.empty ? "delivered" : "empty", records: d ? d.records : [], post: d ? d.post : null });
      });
    });
    if (s.scheduled && !s.scheduled.final) run.labs.forEach(function (recv) { (s.scheduled.sel[recv] || []).forEach(function (src) { out.push({ from: src, to: recv, kind: "scheduled", records: [], post: null, added: s.scheduled.added[recv].indexOf(src) >= 0 }); }); });
    return out;
  }
  function summary(run, s) {       // the fields a round_completed event states, recomputed from display state
    var o = { choices: {}, reading: {}, delivery: {}, scores: {}, ledger: {} };
    run.labs.forEach(function (id) {
      o.choices[id] = s.labs[id].choice ? s.labs[id].choice.label : null; o.reading[id] = s.active[id].slice().sort();
      o.delivery[id] = s.active[id].filter(function (src) { var d = s.deliveredNow[src + ">" + id]; return d && !d.empty; }).sort();
      o.scores[id] = s.labs[id].score; o.ledger[id] = s.labs[id].ledgerCount;
    });
    return o;
  }
  /* Evidence production in round t, as the timeline may show it at state s.
       none     no choice has been committed for the round (not reached, or the research phase did not complete)
       pending  choices are committed but the experiments have not all run: no count yet, and never a zero
       done     every chosen experiment has run; zero is true only if no lab ran the uncertain method */
  function evidenceCell(run, s, t) {
    var h = s.history[t];
    if (!h || !h.chosen) return { status: "none", value: null, zero: false };
    if (h.generated < h.chosen) return { status: "pending", value: null, zero: false };
    return { status: "done", value: h.generatedU, zero: h.generatedU === 0 };
  }
  /* ---- block comparison (Shape of Inquiry): several runs under one play head ---- */
  // The shared clock: setup, then five phases for each of T rounds, then the end. Every panel has its own state.
  function canonicalClock(T) {
    var steps = [{ round: 0, phase: "setup" }], at = {};
    for (var t = 1; t <= T; t++) PHASES.forEach(function (ph) { at[t + ":" + ph] = steps.length; steps.push({ round: t, phase: ph }); });
    steps.push({ round: T, phase: "terminal" });
    return { steps: steps, stepAt: at, lastRound: T, T: T };
  }
  // Where one run stands at a moment of the shared clock. A run that stopped early stays at its own end.
  function panelStep(run, round, phase) {
    if (phase === "setup") return 0;
    if (phase === "terminal") return run.steps.length - 1;
    var i = run.stepAt[round + ":" + phase];
    return i === undefined ? run.steps.length - 1 : i;
  }
  // The round the SHARED clock stands at (0 during setup). It depends on the clock alone, never on which
  // community is inspected: a community that stopped early stays at its own end while the clock moves on.
  function playheadRound(clock, cstep) { return clock.steps[Math.max(0, Math.min(clock.steps.length - 1, cstep))].round; }
  // A record ID is only meaningful inside its own execution: the same local string in two panels is two observations.
  function recordKey(run, recordId) { return (run.manifest.execution_id || run.manifest.run_id) + "::" + recordId; }
  // Observer information: which method is actually better, and how many labs chose it in the round shown so far.
  function betterLabel(run) { return run.manifest.task.actual_state === "better" ? run.uLabel : run.kLabel; }
  function performance(run, s) {
    var h = s.history[s.round], good = betterLabel(run), n = 0, chosen = 0, foreign = 0;
    run.labs.forEach(function (id) { if (h && h.choices[id]) { chosen++; if (h.choices[id] === good) n++; }
      Object.keys(s.labs[id].ledger).forEach(function (r) { if (s.labs[id].ledger[r].from.length) foreign++; }); });
    return { better: good, onBetter: chosen ? n : null, chosen: chosen, uInvestigators: h && h.chosen ? h.u : null, uniqueForeignRecords: foreign,
      readingEdges: run.labs.reduce(function (a, id) { return a + s.active[id].length; }, 0),
      deliveries: Object.keys(s.deliveredNow).filter(function (k) { return !s.deliveredNow[k].empty; }).length };
  }
  // Observer information: for each round reached so far, the share of labs that chose the method that is actually better.
  // One entry per round 1..T; null for a round whose choices are not (all) made yet.
  function convergenceSeries(run, s) {
    var good = betterLabel(run), out = [], t;
    for (t = 1; t <= run.T; t++) { var h = s.history[t], n = 0, chosen = 0;
      run.labs.forEach(function (id) { if (h && h.choices[id]) { chosen++; if (h.choices[id] === good) n++; } });
      out.push(chosen === run.labs.length ? n / chosen : null); }
    return out;
  }

  // Earliest round from which every lab stays on the better method. Needs the complete trajectory: known only at the end.
  function sustainedCorrect(run, s) {
    var good = betterLabel(run), T = run.T, t;
    for (t = 1; t <= T; t++) if (!s.history[t] || s.history[t].chosen !== run.labs.length) return { known: false, round: null, better: good };
    var ok = function (r) { return run.labs.every(function (id) { return s.history[r].choices[id] === good; }); };
    if (!ok(T)) return { known: true, round: null, better: good };
    t = T; while (t > 1 && ok(t - 1)) t--;
    return { known: true, round: t, better: good };
  }

  var NUM = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight"];
  function count(n, noun) { return (NUM[n] || n) + " " + noun + (n === 1 ? "" : "s"); }
  function cap(x) { return x.charAt(0).toUpperCase() + x.slice(1); }
  /* factual event summaries only: counts and identifiers, no causes, no motives */
  function annotations(run, s) {
    var t = s.round, h = s.history[t], out = [], ph = s.phase;
    if (ph === "setup") return ["Setup: each lab holds one private archive of " + run.events[0].payload.protocol.archive_trials + " unscored trials of " + run.uLabel + ". No lab reads any other lab yet."];
    if (ph === "terminal") {
      var term = s.terminal || {};
      if (term.type === "run_incomplete") return ["The run stopped in round " + term.failed_round + ", " + term.failed_phase + " phase: technical failure (" + term.category + ") at " + (term.failed_labs || []).join(", ") + ". This is not a scientific outcome. " + cap(count(term.completed_rounds, "round")) + " completed."];
      var cls = term.final_round_choice_class;
      var endNotes = ["Final round: " + (cls === "split" ? "the labs were split between the two methods." : "all eight labs chose " + (cls === "all_U" ? run.uLabel : run.kLabel) + ".")];
      // Retrospective, and only here: it uses the whole trajectory and the true state, so it is never shown as playback advances.
      var sc = sustainedCorrect(run, s);
      if (sc.known) endNotes.push("Observer, retrospective: " + (sc.round === null ? "the labs did not end unanimously on the method that is actually better (" + sc.better + ")."
        : "from round " + sc.round + " on, all eight labs chose the method that is actually better (" + sc.better + ")."));
      return endNotes;
    }
    if (!h) return out;
    var idx = PHASES.indexOf(ph);
    if (idx >= 0) {
      if (t === 1) out.push("Round 1: no lab has selected a source yet, so nothing is delivered.");
      else {
        var nd = h.deliveries.length;
        out.push("Round " + t + ": " + count(nd, "post") + " delivered" + (h.emptyDeliveries ? ", plus " + count(h.emptyDeliveries, "empty delivery").replace("deliverys", "deliveries") : "") + "; " + (h.firstArrivals + h.repeatArrivals) + " record arrivals, " + h.firstArrivals + " new to the receiver.");
        var top = Object.keys(h.arrivalsByRecord).filter(function (r) { return h.arrivalsByRecord[r] >= 3; }).sort(function (a, b) { return h.arrivalsByRecord[b] - h.arrivalsByRecord[a] || (a < b ? -1 : 1); }).slice(0, 2);
        top.forEach(function (r) { out.push("Round " + t + ": " + count(h.arrivalsByRecord[r], "lab") + " received record " + r + " for the first time."); });
      }
    }
    if (idx >= 1 && h.chosen) {
      var a = 0; run.labs.forEach(function (id) { if (h.choices[id] === "Method A") a++; });
      out.push("Round " + t + ": " + count(a, "lab") + " chose Method A, " + count(h.chosen - a, "lab") + " chose Method B.");
      var spell = 0; for (var r = t; r >= 1 && s.history[r] && s.history[r].chosen && s.history[r].u === 0; r--) spell++;
      if (spell) out.push("No lab chose " + run.uLabel + " for " + count(spell, "round") + ".");
      else if (t > 1 && s.history[t - 1] && s.history[t - 1].u === 0) {
        var gap = 0; for (r = t - 1; r >= 1 && s.history[r].u === 0; r--) gap++;
        out.push(cap(count(h.u, "lab")) + " chose " + run.uLabel + " again after " + count(gap, "round") + " with none.");
      }
    }
    if (idx >= 3) out.push("Round " + t + ": " + (h.publishedOriginal + h.publishedForwarded) + " records attached to posts (" + h.publishedOriginal + " the author's own, " + h.publishedForwarded + " forwarded).");
    if (idx >= 4 && s.scheduled) {
      if (s.scheduled.final) out.push("Final round: no further deliveries are scheduled. The network shown is the one that supplied round " + t + ".");
      else { var tot = 0, add = 0; run.labs.forEach(function (id) { tot += (s.scheduled.sel[id] || []).length; add += (s.scheduled.added[id] || []).length; });
        if (s.scheduled.mode === "imposed") out.push("Round " + t + ": the reading rule schedules every lab to receive every other lab's post in round " + (t + 1) + " (" + tot + " feeds, imposed, not chosen). Nothing has been delivered on them yet.");
        else out.push("Round " + t + ": " + tot + " feeds selected for round " + (t + 1) + (s.scheduled.randomized ? " (allocated at random)" : "") + ", " + add + " of them not read this round. Nothing has been delivered on them yet."); }
    }
    s.failures.forEach(function (f) { if (f.round === t) out.push("Round " + t + ": a request for " + f.lab + " failed (" + f.category + ", " + f.phase + " phase, attempt " + (f.attempt + 1) + (f.charge === "ambiguous" ? "; its charge is unknown and is held as liability" : "") + "). Technical event, not a choice."); });
    return out;
  }

  /* ---- sonification plan: a pure function of the step, so replaying gives the same cues ---- */
  var VOICE_LIMIT = 28;
  function motif(recordId) { var h = hash32(recordId); return [h % 5, (h >>> 8) % 5, (h >>> 16) % 5]; }
  function cues(run, s, focus) {
    var out = [], ph = s.phase, t = s.round, h = s.history[t];
    function mine(a, b) { return !focus || a === focus || b === focus; }
    if (ph === "experiment") run.labs.forEach(function (id) { var r = s.labs[id].result; if (r && r.round === t && mine(id)) out.push({ kind: "experiment", lab: id, method: r.label }); });
    if (ph === "delivery") Object.keys(s.deliveredNow).sort().forEach(function (k) {
      var d = s.deliveredNow[k], ft = k.split(">");
      if (d.empty || !mine(ft[0], ft[1])) return;
      out.push({ kind: "post", from: ft[0], to: ft[1] });
      d.records.forEach(function (r) { out.push({ kind: "record", from: ft[0], to: ft[1], record: r.id, repeat: r.arrival !== "first", motif: motif(r.id) }); });
    });
    if (ph === "schedule" && s.scheduled) run.labs.forEach(function (id) { var n = (s.scheduled.added[id] || []).length; if (n && mine(id)) out.push({ kind: "link", lab: id, count: n }); });
    var total = out.length, grouped = false;
    if (out.length > VOICE_LIMIT) {
      // crowded phase: one record cue per receiver (its first new record, else its first repeat). The visual counts are unchanged.
      grouped = true;
      var seen = {}, kept = [];
      out.forEach(function (c) { if (c.kind !== "record") return; var cur = seen[c.to]; if (!cur || (cur.repeat && !c.repeat)) seen[c.to] = c; });
      out.forEach(function (c) { if (c.kind !== "record" && c.kind !== "post") kept.push(c); });
      Object.keys(seen).sort().forEach(function (k) { var c = clone(seen[k]); c.group = true; kept.push(c); });
      out = kept.slice(0, VOICE_LIMIT);
    }
    return { cues: out, total: total, grouped: grouped };
  }

  var api = { SCHEMA: SCHEMA, PHASES: PHASES, sha256hex: sha256hex, hash32: hash32, loadRun: loadRun, initState: initState, applyStep: applyStep,
    stateLinear: stateLinear, stateAt: stateAt, readers: readers, trailingWeights: trailingWeights, edges: edges, summary: summary,
    annotations: annotations, cues: cues, evidenceCell: evidenceCell, canonicalClock: canonicalClock, panelStep: panelStep,
    recordKey: recordKey, performance: performance, sustainedCorrect: sustainedCorrect, convergenceSeries: convergenceSeries, playheadRound: playheadRound, betterLabel: betterLabel, motif: motif, VOICE_LIMIT: VOICE_LIMIT };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.Replay = api;
})(typeof self !== "undefined" ? self : this);
