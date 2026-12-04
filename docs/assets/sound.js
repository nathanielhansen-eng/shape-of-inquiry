/* Sound for the replays. Building blocks and the two packs are adapted from the swarm viewer's sound engine
   (testbed/swarm/viewer.html, SOUND_PACKS.md) to this study's round-by-round events.

   Design rules carried over: the same events in every pack; each lab has its own pitch and stereo position
   (here: where its node sits on the circle, so the sound matches the picture); per-key throttles so stepping fast
   never piles up; sound is off until the listener turns it on (browsers require a click before audio).

   What a round sounds like (both packs):
   - each lab's choice, in ring order: its own note, bright for the uncertain method, muted and low for the known one;
     a good result on the uncertain method (6+ of 10) adds a fifth above
   - posts arriving: soft glides from a source towards the receiver (one shimmer when everyone hears everyone)
   - the community locking in on the known method (no lab on the uncertain one) darkens; reaching 8 of 8 resolves
   - interventions: a bell for the assigned lab's forced choice; a coin for each bonus point; a marker as the
     intervention starts and ends
*/
const SND = (() => {
  const SCALE = [1, 9 / 8, 5 / 4, 3 / 2, 5 / 3, 2, 9 / 4, 5 / 2];   // pentatonic from G3, one degree per lab seat
  const pitch = (i) => 196 * SCALE[i % SCALE.length];
  let NLABS = 8;
  const panOf = (i) => 0.8 * Math.cos((-90 + 360 / NLABS * i) * Math.PI / 180);   // node's x on the circle
  let AC = null, OUT = null, BUS = null, PACK = null, packId = "airports", on = false;
  const last = {};
  const ok = (key, ms) => { const t = performance.now(); if (t - (last[key] || 0) < ms) return false; last[key] = t; return true; };

  function init() {
    if (AC) return;
    AC = new (window.AudioContext || window.webkitAudioContext)();
    const comp = AC.createDynamicsCompressor(); comp.threshold.value = -20; comp.ratio.value = 8;
    OUT = AC.createGain(); OUT.gain.value = 0.55; OUT.connect(comp); comp.connect(AC.destination);
  }
  let NOISE = null;
  function noiseBuf() { if (!NOISE) { const n = AC.sampleRate * 2 | 0; NOISE = AC.createBuffer(1, n, AC.sampleRate); const d = NOISE.getChannelData(0); for (let i = 0; i < n; i++) d[i] = Math.random() * 2 - 1; } return NOISE; }
  function voice(dest, pan, panTo, t, dur) {
    const g = AC.createGain(); g.gain.value = 0;
    if ((pan || panTo != null) && AC.createStereoPanner) {
      const p = AC.createStereoPanner(); p.pan.value = pan || 0;
      if (panTo != null) { p.pan.setValueAtTime(pan || 0, t); p.pan.linearRampToValueAtTime(panTo, t + dur); }
      g.connect(p); p.connect(dest);
    } else g.connect(dest);
    return g;
  }
  function blip(o) {   // one enveloped oscillator, optionally gliding f0 -> f1 and travelling pan -> panTo
    const t = AC.currentTime + (o.at || 0), dur = o.dur || 0.2, g = voice(o.dest || BUS, o.pan || 0, o.panTo, t, dur), s = AC.createOscillator();
    s.type = o.type || "sine"; s.frequency.setValueAtTime(o.f0, t);
    if (o.f1) s.frequency.exponentialRampToValueAtTime(o.f1, t + (o.glide || dur * 0.8));
    let src = s;
    if (o.lp) { const f = AC.createBiquadFilter(); f.type = "lowpass"; f.frequency.value = o.lp; s.connect(f); src = f; }
    const a = o.attack || 0.004;
    g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(o.peak || 0.15, t + a); g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    src.connect(g); s.start(t); s.stop(t + dur + 0.05);
  }
  function hiss(o) {
    const t = AC.currentTime + (o.at || 0), dur = o.dur || 0.05, g = voice(o.dest || BUS, o.pan || 0, o.panTo, t, dur), src = AC.createBufferSource(), f = AC.createBiquadFilter();
    src.buffer = noiseBuf(); f.type = o.ftype || "bandpass"; f.frequency.setValueAtTime(o.freq || 3000, t); f.Q.value = o.q || 1;
    if (o.freq1) f.frequency.exponentialRampToValueAtTime(o.freq1, t + dur);
    const a = o.attack || 0.002; g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(o.peak || 0.1, t + a); g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    src.connect(f); f.connect(g); src.start(t, Math.random()); src.stop(t + dur + 0.05);
  }
  function bell(f, at, dur, peak, pan) { [[1, 1], [2.76, 0.45], [5.4, 0.2]].forEach(([r, w]) => blip({f0: f * r, dur: dur * (1.2 - r / 8), peak: peak * w, at, pan})); }
  function sing(f, at, dur, peak, o = {}) {   // a soft sung "ah" (sawtooth through formants), for Airports' swells
    const t = AC.currentTime + at, g = voice(BUS, o.pan || 0), src = AC.createOscillator(), vib = AC.createOscillator(), vg = AC.createGain();
    src.type = "sawtooth"; src.frequency.setValueAtTime(f, t); if (o.f1) src.frequency.exponentialRampToValueAtTime(o.f1, t + dur * 0.8);
    vib.frequency.value = 5.5; vg.gain.value = f * 0.004; vib.connect(vg); vg.connect(src.frequency);
    [[730, 8, 3], [1090, 10, 2], [2440, 12, 1.2]].forEach(([fr, q, w]) => { const bp = AC.createBiquadFilter(), wg = AC.createGain(); bp.type = "bandpass"; bp.frequency.value = fr; bp.Q.value = q; wg.gain.value = w; src.connect(bp); bp.connect(wg); wg.connect(g); });
    const a = o.attack || 1; g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(peak, t + a); g.gain.setValueAtTime(peak, t + dur * 0.75); g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    src.start(t); vib.start(t); src.stop(t + dur + 0.05); vib.stop(t + dur + 0.05);
  }
  function makeReverb(sec, decay) {
    const c = AC.createConvolver(), n = AC.sampleRate * sec | 0, b = AC.createBuffer(2, n, AC.sampleRate);
    for (let ch = 0; ch < 2; ch++) { const d = b.getChannelData(ch); for (let i = 0; i < n; i++) d[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / n, decay); }
    c.buffer = b; return c;
  }
  function makeEcho(time, fb, cut) {
    const inp = AC.createGain(), d = AC.createDelay(2), f = AC.createGain(), lp = AC.createBiquadFilter();
    d.delayTime.value = time; f.gain.value = fb; lp.type = "lowpass"; lp.frequency.value = cut;
    inp.connect(d); d.connect(lp); lp.connect(f); f.connect(d);
    return {inp, out: lp};
  }

  const PACKS = {
    airports: {
      label: "Airports",
      // A soft piano note per lab into a long reverb and a slow echo, over a drone whose filter opens as more labs
      // test the uncertain method and closes as they abandon it.
      build() {
        const b = AC.createGain(), dry = AC.createGain(), rv = makeReverb(5, 1.7), wet = AC.createGain(), ec = makeEcho(1.1, 0.45, 1800), ew = AC.createGain();
        dry.gain.value = 0.5; wet.gain.value = 0.85; ew.gain.value = 0.3;
        b.connect(dry); dry.connect(OUT); b.connect(rv); rv.connect(wet); wet.connect(OUT); b.connect(ec.inp); ec.out.connect(ew); ew.connect(rv);
        const dg = AC.createGain(), lp = AC.createBiquadFilter(), o1 = AC.createOscillator(), o2 = AC.createOscillator();
        o1.type = "triangle"; o2.type = "triangle"; o1.frequency.value = 98; o2.frequency.value = 147.3;
        lp.type = "lowpass"; lp.frequency.value = 400; dg.gain.value = 0;
        o1.connect(lp); o2.connect(lp); lp.connect(dg); dg.connect(b); o1.start(); o2.start();
        dg.gain.linearRampToValueAtTime(0.035, AC.currentTime + 2);
        this.drone = {lp, dg, osc: [o1, o2]};
        return b;
      },
      teardown() { if (this.drone) { const t = AC.currentTime; this.drone.osc.forEach(o => { try { o.stop(t + 0.5); } catch (e) {} }); } },
      level(frac) { if (this.drone) this.drone.lp.frequency.setTargetAtTime(160 + 1800 * frac * frac, AC.currentTime, 0.6); },
      piano(f, at, peak, pan) { blip({f0: f, dur: 3.5, attack: 0.012, peak, at, pan}); blip({f0: f * 2, dur: 1.6, attack: 0.01, peak: peak * 0.25, at, pan}); blip({f0: f * 3, dur: 0.6, peak: peak * 0.08, at, pan}); },
      choice(i, onU, good, at) {
        const p = pitch(i), pan = panOf(i);
        if (onU) { this.piano(p * 2, at, 0.05, pan); if (good) this.piano(p * 3, at + 0.18, 0.03, pan); }
        else blip({type: "triangle", f0: p / 2, dur: 1.4, attack: 0.03, lp: 450, peak: 0.035, at, pan});
      },
      receive(i, fromPan, at) { blip({f0: pitch(i) * 4, dur: 0.6, attack: 0.08, peak: 0.008, at, pan: fromPan, panTo: panOf(i)}); },
      everyone(at) { hiss({ftype: "bandpass", freq: 5000, freq1: 2500, q: 2, dur: 0.9, attack: 0.25, peak: 0.02, at}); },
      lockIn(at) { sing(98, at, 5, 0.035, {f1: 87, attack: 1.2}); },
      consensus(at) { [1, 1.25, 1.5, 2].forEach((m, k) => this.piano(196 * m, at + k * 0.25, 0.04, -0.4 + 0.27 * k)); },
      assigned(i, at) { bell(pitch(i) * 2, at, 2.2, 0.04, panOf(i)); },
      bonus(i, at) { blip({f0: pitch(i) * 4, dur: 0.5, peak: 0.025, at, pan: panOf(i)}); blip({f0: pitch(i) * 6, dur: 0.6, peak: 0.02, at: at + 0.08, pan: panOf(i)}); },
      marker(at) { bell(98, at, 4, 0.05, 0); },
      end(at) { sing(98, at, 7, 0.035, {attack: 2.5}); sing(147, at + 0.4, 7, 0.025, {attack: 2.5}); },
    },
    cartoon: {
      label: "Cartoon",
      // Bright, dry and quick: each lab a triangle-wave note; lock-in is a falling slide whistle.
      build() { const b = AC.createGain(); b.connect(OUT); return b; },
      choice(i, onU, good, at) {
        const p = pitch(i), pan = panOf(i);
        if (onU) { blip({type: "triangle", f0: p * 2, peak: 0.13, dur: 0.22, at, pan}); if (good) blip({f0: p * 3, peak: 0.07, dur: 0.25, at: at + 0.06, pan}); }
        else blip({type: "triangle", f0: p / 2, peak: 0.07, dur: 0.14, lp: 700, at, pan});
      },
      receive(i, fromPan, at) { blip({f0: pitch(i) * 4, peak: 0.02, dur: 0.12, at, pan: fromPan, panTo: panOf(i)}); },
      everyone(at) { hiss({freq: 6000, q: 1.5, dur: 0.12, peak: 0.03, at}); },
      lockIn(at) { blip({type: "triangle", f0: 900, f1: 140, glide: 0.8, dur: 0.9, peak: 0.1, at}); },
      consensus(at) { [1, 1.25, 1.5, 2, 2.5].forEach((m, k) => blip({type: "triangle", f0: 392 * m, peak: 0.09, dur: 0.3, at: at + k * 0.07, pan: -0.5 + 0.25 * k})); },
      assigned(i, at) { bell(pitch(i) * 4, at, 0.6, 0.06, panOf(i)); },
      bonus(i, at) { blip({type: "square", f0: 988, peak: 0.035, dur: 0.07, at, pan: panOf(i), lp: 3000}); blip({type: "square", f0: 1319, peak: 0.035, dur: 0.25, at: at + 0.07, pan: panOf(i), lp: 3000}); },
      marker(at) { blip({type: "sawtooth", f0: 220, f1: 330, peak: 0.06, dur: 0.35, lp: 1200, at}); },
      end(at) { [1, 1.5, 2].forEach((m, k) => blip({type: "triangle", f0: 196 * m, peak: 0.08, dur: 1.2, at: at + k * 0.05})); },
    },
  };

  function usePack(id) {
    if (!PACKS[id]) id = "airports";
    packId = id; try { localStorage.setItem("soi-pack", id); } catch (e) {}
    if (!AC || !on) return;
    if (PACK && PACK.teardown) PACK.teardown();
    if (BUS) { const old = BUS; old.gain.setTargetAtTime(0, AC.currentTime, 0.08); setTimeout(() => { try { old.disconnect(); } catch (e) {} }, 600); }
    PACK = PACKS[id]; BUS = PACK.build();
  }
  function setOn(v) {
    on = v;
    if (on) { init(); if (AC.state === "suspended") AC.resume(); if (!PACK) usePack(packId); }
    else if (AC && BUS) { if (PACK && PACK.teardown) PACK.teardown(); const old = BUS; old.gain.setTargetAtTime(0, AC.currentTime, 0.08); setTimeout(() => { try { old.disconnect(); } catch (e) {} }, 600); PACK = null; BUS = null; }
  }

  // Sound one round of a run (D = the run's data, r = the round just reached, 1-based).
  function round(D, r) {
    if (!on || !PACK || r < 1 || !ok("round", 120)) return;
    const row = D.rounds[r - 1], prev = r > 1 ? D.rounds[r - 2] : null, n = D.labs.length, batch = D.batch || 10;
    NLABS = n;
    const onU = row.c.split("").filter(c => c === "U").length, prevU = prev ? prev.c.split("").filter(c => c === "U").length : null;
    if (PACK.level) PACK.level(onU / n);
    // interventions open and close
    if (D.window && (r === D.window[0] || r === D.window[1] + 1)) PACK.marker(0);
    // posts arriving (read this round)
    const all = row.src.every(s => s.length === n - 1);
    if (all) PACK.everyone(0.02);
    else row.src.forEach((s, i) => { if (s.length) PACK.receive(i, panOf(s[0]), 0.02 + i * 0.015); });
    // choices, in ring order
    row.c.split("").forEach((c, i) => {
      const at = 0.08 + i * Math.min(0.05, 0.4 / n), A = D.assigned, isA = A && (A.labs || [A.lab]).includes(D.labs[i]) && r >= A.rounds[0] && r <= A.rounds[1];
      PACK.choice(i, c === "U", c === "U" && row.s[i] >= 0.6 * batch, at);
      if (isA) PACK.assigned(i, at + 0.02);
      if (row.bonus && row.bonus[i]) PACK.bonus(i, at + 0.25);
    });
    // what the community did
    if (onU === 0 && prevU > 0) PACK.lockIn(0.55);
    if (onU === n && prevU != null && prevU < n) PACK.consensus(0.55);
    if (r === D.rounds_total) PACK.end(0.9);
  }
  return {round, setOn, usePack, isOn: () => on, packs: () => Object.entries(PACKS).map(([k, p]) => [k, p.label]),
          packId: () => { try { return localStorage.getItem("soi-pack") || packId; } catch (e) { return packId; } }};
})();
