import { CIRCUITS, buildTrack } from './sim.js';
import { ARMS } from './mem.js';
{
const $ = (id) => document.getElementById(id);
const KINDS = Object.keys(ARMS);
const SHORT = { exact: 'Exact search', pgvector: 'pgvector', ruvector: 'ruVector', 'ruvector-sona': 'ruVector + SONA' };
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const colour = (k) => css('--' + k);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const pct = (x) => (x == null ? '–' : Math.round(x * 100) + '%');
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
const getJSON = async (u) => { const r = await fetch(u); if (!r.ok) throw new Error(u + ' ' + r.status); return r.json(); };
let PUB_R = null, PUB_H = null;
const pubR = getJSON('data/published-racing.json').then((d) => (PUB_R = d));
const pubH = getJSON('data/published-highway.json').then((d) => (PUB_H = d));

// ---------- small SVG line chart ----------
function chart(svg, series, o) {
  const w = svg.clientWidth || 600, h = svg.clientHeight || 300, m = { t: 12, r: 16, b: 42, l: 54 };
  const X = (x) => m.l + ((x - o.x0) / (o.x1 - o.x0 || 1)) * (w - m.l - m.r);
  const Y = (y) => h - m.b - ((y - o.y0) / (o.y1 - o.y0 || 1)) * (h - m.t - m.b);
  const ink = css('--mute'), line = css('--line');
  let s = '';
  const stp = o.step || (o.y1 - o.y0) / 4;
  for (let v = o.y0; v <= o.y1 + 1e-9; v += stp) {
    const y = Y(v);
    s += `<line x1="${m.l}" x2="${w - m.r}" y1="${y}" y2="${y}" stroke="${line}"/><text x="${m.l - 8}" y="${y + 4}" text-anchor="end" font-size="12" fill="${ink}">${esc(o.fy(v))}</text>`;
  }
  for (let i = 0; i <= 5; i++) {
    const v = Math.round(o.x0 + ((o.x1 - o.x0) * i) / 5);
    s += `<text x="${X(v)}" y="${h - m.b + 18}" text-anchor="middle" font-size="12" fill="${ink}">${v}</text>`;
  }
  s += `<text x="${(m.l + w - m.r) / 2}" y="${h - 4}" text-anchor="middle" font-size="13" fill="${ink}">${esc(o.xl)}</text>`;
  s += `<text transform="translate(14 ${(m.t + h - m.b) / 2}) rotate(-90)" text-anchor="middle" font-size="13" fill="${ink}">${esc(o.yl)}</text>`;
  for (const sr of series) {
    const pts = sr.pts.filter((p) => p[1] != null);
    if (!pts.length) continue;
    s += `<polyline fill="none" stroke="${sr.c}" stroke-width="${sr.dash ? 1.6 : 2.6}" ${sr.dash ? 'stroke-dasharray="5 4" opacity=".8"' : ''} points="${pts.map((p) => X(p[0]).toFixed(1) + ',' + Y(Math.max(o.y0, Math.min(o.y1, p[1]))).toFixed(1)).join(' ')}"/>`;
    if (!sr.dash) for (const p of pts) s += `<circle cx="${X(p[0])}" cy="${Y(Math.max(o.y0, Math.min(o.y1, p[1])))}" r="3" fill="${sr.c}"/>`;
  }
  svg.setAttribute('viewBox', `0 0 ${w} ${h}`); svg.innerHTML = s;
}
const legendHTML = (kinds, extra) => kinds.map((k) => `<span><i class="dot" style="background:${colour(k)}"></i>${esc(SHORT[k])}</span>`).join('') +
  `<span><svg width="28" height="8"><line x1="0" x2="28" y1="4" y2="4" stroke="currentColor" stroke-width="2"/></svg>${esc(extra[0])}</span>` +
  `<span><svg width="28" height="8"><line x1="0" x2="28" y1="4" y2="4" stroke="currentColor" stroke-width="1.6" stroke-dasharray="5 4"/></svg>${esc(extra[1])}</span>`;

// ---------- Chapter 9: racing, live ----------
const tracks = CIRCUITS.map(buildTrack);
$('r-seed').innerHTML = [1, 2, 3, 4, 5, 6, 7, 8].map((s) => `<option>${s}</option>`).join('');
$('r-circuit').innerHTML = CIRCUITS.map((c, i) => `<option value="${i}" ${i === 4 ? 'selected' : ''}>${esc(c.name)}</option>`).join('');
$('r-panels').innerHTML = KINDS.map((k) => `<div class="panel" id="rp-${k}"><h3><i class="dot" style="background:${colour(k)}"></i>${esc(SHORT[k])}</h3>
  <canvas width="480" height="360" aria-label="${esc(SHORT[k])} car on the circuit"></canvas>
  <div class="stats"><div>Training laps<b data-f="train">–</b></div><div>Unseen laps<b data-f="held">–</b></div>
  <div>Episode<b data-f="ep">–</b></div><div>Memory<b data-f="mem">–</b></div></div>
  <div class="small" data-f="info">Waiting</div></div>`).join('');
$('r-legend').innerHTML = legendHTML(KINDS, ['Live in this tab', 'Published, same seed']);
const R = { runs: {}, workers: [], metric: 'train', sel: new Set(KINDS), paused: false };
$('r-stores').innerHTML = KINDS.map((k) => `<button data-k="${k}" aria-pressed="true"><i class="dot" style="background:${colour(k)};display:inline-block;margin-inline-end:6px"></i>${esc(SHORT[k])}</button>`).join('');
$('r-stores').querySelectorAll('button').forEach((b) => (b.onclick = () => {
  const k = b.dataset.k; if (R.sel.has(k)) { if (R.sel.size > 1) R.sel.delete(k); } else R.sel.add(k);
  $('r-stores').querySelectorAll('button').forEach((x) => x.setAttribute('aria-pressed', R.sel.has(x.dataset.k)));
  if (!R.workers.length) KINDS.forEach((kk) => $('rp-' + kk).classList.toggle('off', !R.sel.has(kk))); drawRaceChart();
}));
// The three HNSW stores fetch WebAssembly from the npm mirror on cdn.jsdelivr.net. Where a page's sandbox blocks that
// (as on claude.ai), only exact search runs here and the others point to the full copy.
const cdnCheck = fetch('https://cdn.jsdelivr.net/npm/@ruvector/wasm@0.2.1/package.json').then((r) => r.ok).catch(() => false).then((ok) => {
  if (ok) return;
  $('r-offsite').hidden = false; R.sel = new Set(['exact']);
  $('r-stores').querySelectorAll('button').forEach((b) => { const on = b.dataset.k === 'exact'; b.setAttribute('aria-pressed', on); if (!on) { b.disabled = true; b.dataset.locked = '1'; } });
  KINDS.forEach((k) => { if (k !== 'exact') { $('rp-' + k).classList.add('off'); rset(k, 'info', 'Runs in the full version linked above'); } });
  drawRaceChart();
});
$('r-pause').onclick = () => { R.paused = !R.paused; $('r-pause').textContent = R.paused ? 'Play the cars' : 'Pause the cars'; };
const trackCache = new Map();
function trackImage(ti, cv) {
  const key = ti + ':' + cv.width;
  if (trackCache.has(key)) return trackCache.get(key);
  const T = tracks[ti], W = T.W * 0.5, H = T.H * 0.5;
  const sc = Math.min(cv.width / W, cv.height / H), ox = (cv.width - W * sc) / 2, oy = (cv.height - H * sc) / 2;
  const off = new OffscreenCanvas(cv.width, cv.height), g = off.getContext('2d');
  g.fillStyle = '#2f5d34'; g.fillRect(0, 0, cv.width, cv.height);
  const P = (x, y) => [ox + (x - T.minX) * sc, oy + (y - T.minY) * sc];
  g.lineJoin = 'round'; g.beginPath(); T.pts.forEach(([x, y], i) => { const [a, b] = P(x, y); i ? g.lineTo(a, b) : g.moveTo(a, b); }); g.closePath();
  g.strokeStyle = '#e9e6de'; g.lineWidth = (T.spec.width + 1) * sc; g.stroke();
  g.strokeStyle = '#55565c'; g.lineWidth = T.spec.width * sc; g.stroke();
  g.setLineDash([6, 8]); g.strokeStyle = 'rgba(255,255,255,.35)'; g.lineWidth = 1; g.stroke(); g.setLineDash([]);
  for (const [cx, cy, cr] of T.cones) { const [a, b] = P(cx, cy); g.fillStyle = '#ff7a1a'; g.beginPath(); g.arc(a, b, Math.max(2.5, cr * sc), 0, 7); g.fill(); }
  const [sx, sy] = P(...T.pts[0]); g.fillStyle = '#fff'; g.fillRect(sx - 3, sy - 3, 6, 6);
  const v = { img: off, P, sc }; trackCache.set(key, v); return v;
}
function drawRace(k, t) {
  const run = R.runs[k], cv = document.querySelector(`#rp-${k} canvas`), g = cv.getContext('2d');
  const ti = +$('r-circuit').value, tv = trackImage(ti, cv);
  g.drawImage(tv.img, 0, 0);
  const ep = $('r-ckpt').value === 'latest' ? run?.lastEp : +$('r-ckpt').value;
  const d = run && run.byEp && run.byEp[ep] && run.byEp[ep].find((x) => x.ti === ti);
  if (!d) return;
  const n = d.path.length / 3, f = Math.min(n - 1, Math.floor(t));
  g.strokeStyle = colour(k); g.lineWidth = 2.2; g.globalAlpha = .55; g.beginPath();
  for (let i = 0; i <= f; i++) { const [a, b] = tv.P(d.path[3 * i], d.path[3 * i + 1]); i ? g.lineTo(a, b) : g.moveTo(a, b); }
  g.stroke(); g.globalAlpha = 1;
  const [x, y] = tv.P(d.path[3 * f], d.path[3 * f + 1]), h = d.path[3 * f + 2];
  g.save(); g.translate(x, y); g.rotate(h); g.fillStyle = colour(k); g.strokeStyle = '#fff'; g.lineWidth = 1.5;
  g.fillRect(-7, -4, 14, 8); g.strokeRect(-7, -4, 14, 8); g.restore();
  if (f === n - 1) {
    g.fillStyle = 'rgba(0,0,0,.6)'; g.fillRect(8, 8, 190, 26); g.fillStyle = '#fff'; g.font = '600 14px Inter,sans-serif';
    g.fillText(d.crashed ? `Crashed at ${pct(d.lap)} of the lap` : 'Lap complete', 16, 26);
  }
  g.fillStyle = 'rgba(0,0,0,.6)'; g.fillRect(8, cv.height - 32, 230, 24); g.fillStyle = '#fff'; g.font = '13px Inter,sans-serif';
  g.fillText(`Checkpoint at episode ${ep}, no exploration`, 14, cv.height - 15);
}
let rt = 0, rlast = 0;
function raceLoop(ts) {
  const dt = Math.min(100, ts - (rlast || ts)); rlast = ts; if (!R.paused) rt += dt * 0.06;
  let maxN = 0;
  for (const k of KINDS) { const run = R.runs[k], ep = $('r-ckpt').value === 'latest' ? run?.lastEp : +$('r-ckpt').value;
    const d = run?.byEp?.[ep]?.find((x) => x.ti === +$('r-circuit').value); if (d) maxN = Math.max(maxN, d.path.length / 3); }
  if (rt > maxN + 60) rt = 0;
  for (const k of KINDS) drawRace(k, reduce ? 1e9 : rt);
  requestAnimationFrame(raceLoop);
}
requestAnimationFrame(raceLoop);
$('r-circuit').onchange = $('r-ckpt').onchange = () => { rt = 0; };
function ckptOptions() {
  const eps = [...new Set(Object.values(R.runs).flatMap((r) => Object.keys(r.byEp || {}).map(Number)))].sort((a, b) => a - b);
  const cur = $('r-ckpt').value;
  $('r-ckpt').innerHTML = '<option value="latest">Latest</option>' + eps.map((e) => `<option value="${e}">Episode ${e}</option>`).join('');
  $('r-ckpt').value = [...$('r-ckpt').options].some((o) => o.value === cur) ? cur : 'latest';
}
function drawRaceChart() {
  const seed = +$('r-seed').value, len = +$('r-len').value, held = R.metric === 'held';
  const series = [];
  if (PUB_R) for (const k of KINDS.filter((x) => R.sel.has(x))) series.push({ c: colour(k), dash: 1, pts: PUB_R[k][seed].pts.filter((p) => p[0] <= len).map((p) => [p[0], (held ? p[2] : p[1]) * 100]) });
  for (const k of KINDS) if (R.runs[k]) series.push({ c: colour(k), pts: R.runs[k].rows.map((r) => [r.episode, (held ? r.heldOutLap : r.trainLap) * 100]) });
  chart($('r-chart'), series, { x0: 0, x1: len, y0: 0, y1: 100, step: 25, fy: (v) => Math.round(v) + '%', xl: 'Training episodes', yl: held ? 'Lap completed, unseen circuits' : 'Lap completed, training circuits' });
}
for (const [id, m] of [['r-m-train', 'train'], ['r-m-held', 'held']]) $(id).onclick = () => { R.metric = m; $('r-m-train').setAttribute('aria-pressed', m === 'train'); $('r-m-held').setAttribute('aria-pressed', m === 'held'); drawRaceChart(); };
$('r-seed').onchange = $('r-len').onchange = drawRaceChart;
const rset = (k, f, v) => { const el = document.querySelector(`#rp-${k} [data-f=${f}]`); if (el) el.textContent = v; };
function stopRace() { R.workers.forEach((w) => w.terminate()); R.workers = []; $('r-run').disabled = false; $('r-stop').disabled = true; $('r-stores').querySelectorAll('button').forEach((b) => (b.disabled = !!b.dataset.locked)); }
$('r-stop').onclick = () => { stopRace(); $('r-status').textContent = 'Stopped. The cars show the last checkpoint each store reached. Change the stores or seed and press Run again.'; };
$('r-run').onclick = () => {
  stopRace(); R.runs = {}; rt = 0;
  const seed = +$('r-seed').value, episodes = +$('r-len').value, kinds = KINDS.filter((k) => R.sel.has(k));
  $('r-run').disabled = true; $('r-stop').disabled = false; $('r-stores').querySelectorAll('button').forEach((b) => (b.disabled = true));
  KINDS.forEach((k) => { $('rp-' + k).classList.toggle('off', !R.sel.has(k)); if (!R.sel.has(k)) { ['train', 'held', 'ep', 'mem'].forEach((f) => rset(k, f, '–')); rset(k, 'info', $('r-offsite').hidden ? 'Not in this run' : 'Runs in the full version linked above'); } });
  $('r-status').textContent = `Running seed ${seed}, ${episodes} episodes: ${kinds.map((k) => SHORT[k]).join(', ')}. Press Stop the run at any time.`;
  let done = 0;
  for (const k of kinds) {
    const w = new Worker(new URL('./race-worker.js', import.meta.url), { type: 'module' });
    R.workers.push(w); R.runs[k] = { rows: [], byEp: {}, lastEp: 0 };
    ['train', 'held', 'ep', 'mem'].forEach((f) => rset(k, f, '–'));
    w.onmessage = ({ data: m }) => {
      const run = R.runs[k];
      if (m.type === 'status') rset(k, 'info', m.text);
      else if (m.type === 'ready') { run.backend = m.backend; rset(k, 'info', `${m.backend}, version ${m.version}`); }
      else if (m.type === 'progress') { rset(k, 'ep', `${m.episode} of ${episodes}`); rset(k, 'mem', m.memSize.toLocaleString()); }
      else if (m.type === 'eval') {
        const r = m.row; run.rows.push(r); run.byEp[r.episode] = m.drives; run.lastEp = r.episode; ckptOptions();
        rset(k, 'train', pct(r.trainLap)); rset(k, 'held', pct(r.heldOutLap)); rset(k, 'ep', `${r.episode} of ${episodes}`); rset(k, 'mem', r.memSize.toLocaleString());
        rset(k, 'info', `${run.backend}. Search ${r.knnMsP50 == null ? '–' : r.knnMsP50.toFixed(2) + ' ms'} per lookup${r.sonaDrift !== undefined ? `. SONA shift ${r.sonaDrift.toExponential(1)}` : ''}. ${Math.round(r.seconds)} s`);
        const pub = PUB_R && PUB_R[k][seed].pts.find((p) => p[0] === r.episode);
        if (k === 'exact' && pub) run.match = (run.match ?? true) && Math.abs(pub[1] - r.trainLap) < 1e-3 && Math.abs(pub[2] - r.heldOutLap) < 1e-3;
        drawRaceChart();
      } else if (m.type === 'done') {
        done++; rset(k, 'info', `${run.backend}. Finished in ${Math.round(m.seconds)} s.`);
        if (done === kinds.length) {
          stopRace();
          const ex = R.runs.exact?.match;
          $('r-status').textContent = `Finished. The cars now replay their drive from the latest checkpoint; pick another checkpoint or circuit above, or pause them. ${ex === true ? 'The exact-search run matched the published numbers at every checkpoint.' : ex === false ? 'The exact-search run differed from the published numbers; please tell us which browser you used.' : ''}`;
        }
      } else if (m.type === 'error') { rset(k, 'info', 'Could not run: ' + m.text); if (++done === kinds.length) stopRace(); }
    };
    w.onerror = (e) => rset(k, 'info', 'Could not start: ' + (e.message || 'blocked by the browser'));
    w.postMessage({ kind: k, seed, episodes, every: 25 });
  }
};
pubR.then(drawRaceChart);

// ---------- Chapter 10: driving, live or replay ----------
$('d-arm').innerHTML = KINDS.map((k) => `<option value="${k}">${esc(SHORT[k])}</option>`).join('');
const D = { mode: 'live', worker: null, roads: {}, drives: [], sel: { ckpt: null, env: null }, t: 0, playing: true, rows: {}, replayCache: {} };
const ENV_NAME = { 'racetrack-v1': 'Racetrack', 'racetrack-large-v1': 'Large racetrack', 'racetrack-oval-v1': 'Oval (never trained on)', 'highway-fast-v0': 'Highway', 'merge-v1': 'Merge', 'roundabout-v1': 'Roundabout' };
// The live Python run needs the simulator's wheels beside the page. The copy in the project's repository has them;
// a copy without them sends viewers there for live runs and offers the replay here.
let pyLive = null;
const pyCheck = fetch('wheels/highway_env-1.12.2-py3-none-any.whl', { method: 'HEAD' }).then((r) => (pyLive = r.ok)).catch(() => (pyLive = false));
function setMode(m) {
  D.mode = m; $('d-live').setAttribute('aria-pressed', m === 'live'); $('d-replay').setAttribute('aria-pressed', m === 'replay');
  $('d-live-ctrls').hidden = m !== 'live' || !pyLive; $('d-offsite').hidden = m !== 'live' || pyLive !== false;
  $('d-bar').parentElement.hidden = m !== 'live' || !pyLive; loadView();
}
$('d-live').onclick = () => setMode('live'); $('d-replay').onclick = () => setMode('replay');
$('d-scen').onchange = $('d-arm').onchange = () => loadView();
$('d-play').onclick = () => { D.playing = !D.playing; $('d-play').textContent = D.playing ? 'Pause' : 'Play'; };
const key = () => `${$('d-scen').value}|${$('d-arm').value}`;
async function loadView() {
  D.drives = []; D.roads = {}; D.sel = { ckpt: null, env: null }; D.t = 0; D.replayEvals = null;
  const sc = $('d-scen').value, k = $('d-arm').value;
  if (D.mode === 'replay') {
    $('d-status').textContent = 'Loading the recorded drives…'; $('d-bar').style.width = '0';
    try {
      const f = `data/replay/${sc}-${k}.json`;
      const d = D.replayCache[f] || (D.replayCache[f] = await getJSON(f));
      if (D.mode !== 'replay' || key() !== `${sc}|${k}`) return;
      D.roads = d.roads; D.drives = d.drives; D.replayEvals = d.evals;
      $('d-status').textContent = `Recorded on our server: ${SHORT[k]}, seed 1, ${sc}. These drives use no exploration.`;
    } catch (e) { $('d-status').innerHTML = `<span class="err">Could not load the replay.</span>`; }
  } else {
    const live = D.rows[key()];
    D.drives = live?.drives || []; D.roads = live?.roads || {};
    if (!D.worker) $('d-status').textContent = !pyLive ? '' : live ? 'Showing your last live run for this store and scenario.' : 'Press Run live to start. The first run downloads Python and the simulator, about 25 MB.';
  }
  pickDefaults(); renderChips(); drawDriveChart();
}
function pickDefaults() {
  const eps = [...new Set(D.drives.map((d) => d.episode))];
  if (!eps.includes(D.sel.ckpt)) D.sel.ckpt = eps.at(-1) ?? null;
  const envs = [...new Set(D.drives.filter((d) => d.episode === D.sel.ckpt).map((d) => d.env))];
  if (!envs.includes(D.sel.env)) D.sel.env = envs.find((e) => /oval/.test(e)) || envs[0] || null;
}
function renderChips() {
  const eps = [...new Set(D.drives.map((d) => d.episode))];
  $('d-ckpt').innerHTML = eps.length ? eps.map((e) => `<button data-e="${e}" aria-pressed="${e === D.sel.ckpt}">Episode ${e}</button>`).join('') : '<span class="small">None yet</span>';
  const envs = [...new Set(D.drives.filter((d) => d.episode === D.sel.ckpt).map((d) => d.env))];
  $('d-env').innerHTML = envs.map((e) => `<button data-v="${esc(e)}" aria-pressed="${e === D.sel.env}">${esc(ENV_NAME[e] || e)}</button>`).join('');
  $('d-ckpt').querySelectorAll('button').forEach((b) => (b.onclick = () => { D.sel.ckpt = +b.dataset.e; D.t = 0; pickDefaults(); renderChips(); }));
  $('d-env').querySelectorAll('button').forEach((b) => (b.onclick = () => { D.sel.env = b.dataset.v; D.t = 0; renderChips(); }));
  const d = current();
  $('d-note').textContent = d ? `Memory held ${d.memSize.toLocaleString()} moments at this checkpoint. Score for this drive: ${d.ret.toFixed(1)}${d.crashed ? ', ended in a crash' : ''}.` : '';
}
const current = () => D.drives.find((d) => d.episode === D.sel.ckpt && d.env === D.sel.env);
const boundsCache = new Map();
function roadBounds(name) {
  if (boundsCache.has(name + JSON.stringify(D.roads[name]?.length))) return boundsCache.get(name + JSON.stringify(D.roads[name]?.length));
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const l of D.roads[name] || []) for (const [x, y] of l.p) { x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); }
  const b = { x0, y0, x1, y1 }; boundsCache.set(name + JSON.stringify(D.roads[name]?.length), b); return b;
}
function drawDrive() {
  const cv = $('drive-canvas'), dpr = Math.min(2, devicePixelRatio || 1);
  const W = cv.clientWidth, H = cv.clientHeight;
  if (cv.width !== Math.round(W * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
  const g = cv.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.fillStyle = '#3d6b42'; g.fillRect(0, 0, W, H);
  const d = current();
  if (!d) {
    g.fillStyle = '#fff'; g.font = '16px Inter,sans-serif'; g.textAlign = 'center';
    g.fillText(D.mode === 'live' ? (pyLive === false ? 'Live runs are in the copy linked above. Replay works here.' : 'Drives appear here at each checkpoint of a live run') : 'Loading…', W / 2, H / 2); g.textAlign = 'start';
    $('d-hud').innerHTML = ''; return;
  }
  const n = d.frames.length, f = Math.min(n - 1, Math.floor(D.t));
  const fr = d.frames[f], ego = fr[0], b = roadBounds(d.env);
  const span = Math.max(b.x1 - b.x0, b.y1 - b.y0);
  let sc, cx, cy;
  if (span < 260) { sc = Math.min(W / (b.x1 - b.x0 + 20), H / (b.y1 - b.y0 + 20)); cx = (b.x0 + b.x1) / 2; cy = (b.y0 + b.y1) / 2; }
  else { sc = Math.max(4, W / 110); cx = ego[0] + 20; cy = ego[1]; }
  const P = (x, y) => [W / 2 + (x - cx) * sc, H / 2 + (y - cy) * sc];
  g.lineCap = 'butt'; g.lineJoin = 'round';
  for (const l of D.roads[d.env] || []) {
    g.beginPath(); l.p.forEach(([x, y], i) => { const [a, c] = P(x, y); i ? g.lineTo(a, c) : g.moveTo(a, c); });
    g.strokeStyle = '#5a5b61'; g.lineWidth = l.w * sc + 1; g.stroke();
  }
  for (const l of D.roads[d.env] || []) {
    g.beginPath(); l.p.forEach(([x, y], i) => { const [a, c] = P(x, y); i ? g.lineTo(a, c) : g.moveTo(a, c); });
    g.setLineDash([4, 10]); g.strokeStyle = 'rgba(255,255,255,.28)'; g.lineWidth = 1; g.stroke(); g.setLineDash([]);
  }
  g.strokeStyle = colour($('d-arm').value); g.lineWidth = 3; g.globalAlpha = .6; g.beginPath();
  for (let i = Math.max(0, f - 40); i <= f; i++) { const [a, c] = P(d.frames[i][0][0], d.frames[i][0][1]); i > Math.max(0, f - 40) ? g.lineTo(a, c) : g.moveTo(a, c); }
  g.stroke(); g.globalAlpha = 1;
  { const [a, c] = P(ego[0], ego[1]); g.fillStyle = 'rgba(255,214,0,.35)'; g.beginPath(); g.arc(a, c, Math.max(12, ego[3] * sc * .9), 0, 7); g.fill(); }
  fr.forEach(([x, y, h, L, Wd, crashed], i) => {
    const [a, c] = P(x, y); g.save(); g.translate(a, c); g.rotate(h);
    g.fillStyle = i === 0 ? colour($('d-arm').value) : '#d8d4c8'; g.fillRect(-L * sc / 2, -Wd * sc / 2, L * sc, Wd * sc);
    g.lineWidth = crashed ? 3 : i === 0 ? 2 : 1; g.strokeStyle = crashed ? '#ff2d4b' : i === 0 ? '#ffd600' : '#4a4a4a'; g.strokeRect(-L * sc / 2, -Wd * sc / 2, L * sc, Wd * sc);
    g.restore();
  });
  const sum = d.rewards.slice(0, f).reduce((s, x) => s + x, 0);
  $('d-hud').innerHTML = `<div>Step<b>${f} of ${n - 1}</b></div><div>Score so far<b>${sum.toFixed(1)}</b></div>`;
}
let dlast = 0;
function driveLoop(ts) {
  const dt = Math.min(100, ts - (dlast || ts)); dlast = ts;
  const d = current();
  if (d && D.playing) { D.t += (dt / 1000) * 5 * +$('d-speed').value; if (D.t > d.frames.length + 8) D.t = 0; }
  if (reduce && d && !D.playing) D.t = d.frames.length - 1;
  drawDrive(); requestAnimationFrame(driveLoop);
}
requestAnimationFrame(driveLoop);
function drawDriveChart() {
  const sc = $('d-scen').value, k = $('d-arm').value, seed = D.mode === 'replay' ? 1 : +$('d-seed').value;
  const series = [], legendKinds = [];
  let x1 = 50, y0 = 0, y1 = 10;
  const push = (kk, pts, dash) => { series.push({ c: colour(kk), pts, dash }); for (const p of pts) if (p[1] != null) { y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]); x1 = Math.max(x1, p[0]); } };
  const unseen = sc === 'racetrack';
  if (PUB_H) { const p = PUB_H[sc][k][seed]; push(k, p.map((r) => [r[0], unseen ? r[2] : r[1]]), 1); }
  if (D.mode === 'replay' && D.replayEvals) push(k, D.replayEvals.map((r) => [r[0], unseen ? r[2] : r[1]]));
  for (const kk of KINDS) { if (D.mode === 'replay') break; const live = D.rows[`${sc}|${kk}`]; if (live && live.seed === seed) { push(kk, live.rows.map((r) => [r.episode, unseen ? r.unseenRet : r.ret])); legendKinds.push(kk); } }
  if (!legendKinds.includes(k)) legendKinds.unshift(k);
  $('d-legend').innerHTML = legendHTML(legendKinds, [D.mode === 'live' ? 'Live in this tab' : 'Recorded rerun (the replay)', `Published, ${SHORT[k]}, seed ${seed}`]);
  const stp = [5, 10, 20, 25, 50, 100].find((x) => (y1 - y0) / x <= 6) || 200;
  chart($('d-chart'), series, { x0: 0, x1, y0: Math.floor(y0 / stp) * stp, y1: Math.ceil(y1 / stp) * stp, step: stp, fy: (v) => Math.round(v), xl: 'Training episodes', yl: unseen ? 'Score on the unseen oval' : 'Score per drive' });
}
function stopDrive(msg) { if (D.worker) { D.worker.terminate(); D.worker = null; } $('d-run').disabled = false; $('d-stop').disabled = true; if (msg) $('d-status').textContent = msg; }
$('d-stop').onclick = () => stopDrive('Stopped.');
$('d-run').onclick = () => {
  stopDrive(); const sc = $('d-scen').value, k = $('d-arm').value, seed = +$('d-seed').value, quick = $('d-len').value === '1';
  const live = (D.rows[`${sc}|${k}`] = { seed, rows: [], drives: [], roads: {} });
  D.drives = live.drives; D.roads = live.roads; D.sel = { ckpt: null, env: null };
  const w = new Worker(new URL('./drive-worker.js', import.meta.url), { type: 'module' }); D.worker = w;
  $('d-run').disabled = true; $('d-stop').disabled = false; $('d-bar').style.width = '0';
  let backend = '';
  w.onmessage = ({ data: m }) => {
    if (m.type === 'status') $('d-status').textContent = m.text;
    else if (m.type === 'ready') { backend = m.backend; $('d-status').textContent = `Running ${SHORT[k]} on ${sc}, seed ${seed}${quick ? ', quick' : ''}. Python simulator: highway-env ${m.S.highway_env}, numpy ${m.S.numpy}.`; }
    else if (m.type === 'progress') { $('d-bar').style.width = (100 * m.episode / m.episodes) + '%'; $('d-status').textContent = `Training episode ${m.episode} of ${m.episodes}. Memory ${m.memSize.toLocaleString()} moments. ${Math.round(m.seconds)} s so far. Store: ${backend}.`; }
    else if (m.type === 'eval') {
      live.rows.push(m.row); Object.assign(live.roads, m.roads); live.drives.push(...m.drives);
      const pub = !quick && PUB_H && PUB_H[sc][k][seed].find((p) => p[0] === m.row.episode);
      if (pub && k === 'exact') live.match = (live.match ?? true) && Math.abs(pub[1] - m.row.ret) < 0.01 && (pub[2] == null || Math.abs(pub[2] - m.row.unseenRet) < 0.01);
      if (key() === `${sc}|${k}` && D.mode === 'live') { D.drives = live.drives; D.roads = live.roads; const prev = D.sel.ckpt; pickDefaults(); D.sel.ckpt = m.row.episode; pickDefaults(); if (prev !== D.sel.ckpt) D.t = 0; renderChips(); }
      drawDriveChart();
    } else if (m.type === 'done') { stopDrive(`Finished in ${Math.round(m.seconds)} s.${live.match === true ? ' Every checkpoint matched the published run exactly.' : live.match === false ? ' Some checkpoints differ from the published run (see the explanation below).' : ''} Pick another store and run again to compare.`); $('d-bar').style.width = '100%'; }
    else if (m.type === 'error') {
      stopDrive();
      $('d-status').innerHTML = `<span class="err">The live run could not start: ${esc(m.text)}.</span> Your browser or network may block the Python download from cdn.jsdelivr.net. The replay still works, and the repository runs the same code on your own machine.`;
    }
  };
  w.onerror = (e) => { stopDrive(); $('d-status').innerHTML = `<span class="err">The live run could not start: ${esc(e.message || 'blocked by the browser')}.</span> The replay still works.`; };
  w.postMessage({ scenario: sc, kind: k, seed, quick });
};
$('d-seed').onchange = drawDriveChart;
Promise.all([pubH, pyCheck]).then(() => setMode(pyLive ? 'live' : 'replay'));
const ro = new ResizeObserver(() => { drawRaceChart(); drawDriveChart(); }); ro.observe(document.body);
}
