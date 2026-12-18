// JSON-lines bridge so Python experiments can use the same memory backends as the Node ones.
// stdin: {"op":"init","kind":"pgvector","dim":25} | {"op":"add","items":[[v,a,g],...]} | {"op":"knn","v":[...],"k":12}
//        {"op":"learn","states":[[...]],"rewards":[...],"quality":0.5} | {"op":"info"} | {"op":"close"}
// stdout: one JSON reply per request.
import readline from 'node:readline';
import { makeMemory } from './backends.mjs';

let mem = null;
const rl = readline.createInterface({ input: process.stdin });
const out = (x) => process.stdout.write(JSON.stringify(x) + '\n');
const queue = [];
let busy = false;
async function handle(m) {
  if (m.op === 'init') { mem = makeMemory(m.kind, m.dim, { forceEvery: m.forceEvery || 10 }); await mem.init(); return { ok: true, name: mem.name, version: mem.version || null }; }
  if (m.op === 'add') { await mem.add(m.items.map(([v, a, g]) => ({ v, a, g }))); return { ok: true }; }
  if (m.op === 'knn') { const t = process.hrtime.bigint(); const r = await mem.knn(m.v, m.k); return { r: r.map((x) => [x.a, x.g, x.d]), ms: Number(process.hrtime.bigint() - t) / 1e6 }; }
  if (m.op === 'learn') { if (mem.learn) mem.learn(m.states, m.rewards, m.quality); return { ok: true, drift: mem.drift ? mem.drift.at(-1) : null }; }
  if (m.op === 'info') return { name: mem.name, version: mem.version || null, sona: mem.stats ? mem.stats() : null };
  if (m.op === 'close') { await mem.close(); setTimeout(() => process.exit(0), 10); return { ok: true }; }
  throw new Error('bad op ' + m.op);
}
rl.on('line', (line) => { queue.push(JSON.parse(line)); pump(); });
async function pump() {
  if (busy) return; busy = true;
  while (queue.length) { const m = queue.shift(); try { out(await handle(m)); } catch (e) { out({ error: String(e) }); } }
  busy = false;
}
