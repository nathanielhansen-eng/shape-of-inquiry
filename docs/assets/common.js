// Shared helpers. All agent text is inserted with textContent, never innerHTML.
const NAV = [["index.html", "Overview"], ["runs.html", "Runs"], ["explore.html", "Parameter space"], ["build.html", "Build a run"], ["tutorial/index.html", "Tutorial"], ["about.html", "About & data"]];
function nav(active, base = "") {
  const n = document.createElement("nav"); n.className = "top";
  const b = document.createElement("a"); b.className = "brand"; b.href = base + "index.html"; b.textContent = "The Shape of Inquiry"; n.append(b);
  for (const [href, label] of NAV) {
    const a = document.createElement("a"); a.href = base + href; a.textContent = label; if (href === active) a.className = "on"; n.append(a);
  }
  document.querySelector(".wrap").prepend(n);
}
function spark(onU, w0, w1) {   // 40-round line of labs on the uncertain method, demo-site tile geometry
  const N = onU.length, pts = onU.map((v, i) => `${(3 + i * 94 / (N - 1)).toFixed(1)},${(27 - v * 22 / 8).toFixed(1)}`).join(" ");
  const ok = onU[N - 1] === 8;
  let band = "";
  if (w0) band = `<rect x="${3 + (w0 - 1) * 94 / (N - 1)}" y="0" width="${(w1 - w0) * 94 / (N - 1)}" height="30" fill="var(--gold)" opacity=".18"/>`;
  return `<svg viewBox="0 0 100 30" preserveAspectRatio="none" aria-hidden="true">${band}<polyline points="${pts}" fill="none" stroke="${ok ? "var(--b)" : "var(--ink)"}" stroke-width="2.6" stroke-linejoin="round" vector-effect="non-scaling-stroke"/></svg>`;
}
async function getJSON(u) { const r = await fetch(u); if (!r.ok) throw new Error(u + " " + r.status); return r.json(); }
