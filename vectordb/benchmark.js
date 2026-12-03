// HNSW vs brute force: recall@k and speed-up.
// Usage:  node benchmark.js [N] [DIMS] [QUERIES] [clustered|uniform]
//   e.g.  node benchmark.js 20000 64 200 clustered
// It loads the search classes straight out of server.js, so nothing there needs to change.

import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const N = +process.argv[2] || 10000;
const DIMS = +process.argv[3] || 64;
const QUERIES = +process.argv[4] || 200;   // (a 4th number argument; the word 'uniform' may follow)
const MODE = process.argv[5] === 'uniform' || process.argv[4] === 'uniform' ? 'uniform' : 'clustered';
const K = 10;

// ── pull the classes out of server.js (from the distance metrics up to the VectorDB class) ──
const src = fs.readFileSync(path.join(__dirname, 'server.js'), 'utf8');
const start = src.indexOf('//  DISTANCE METRICS');
const end = src.indexOf('//  VECTOR DATABASE');
if (start < 0 || end < 0) { console.error('Could not find the section markers in server.js'); process.exit(1); }
const { cosine, BruteForce, HNSW } = new Function(
  src.slice(start, end) + '\nreturn { cosine, BruteForce, HNSW };'
)();

// ── reproducible clustered data (real embeddings are clustered, not uniform) ──
function rng(seed) {
  return () => { seed |= 0; seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
const rand = rng(1234);
const gauss = () => Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());
const centers = Array.from({ length: 50 }, () => Array.from({ length: DIMS }, gauss));
const point = MODE === 'uniform' ? () => Array.from({ length: DIMS }, gauss) : () => { const c = centers[Math.floor(rand() * centers.length)]; return c.map(x => x + 0.5 * gauss()); };

const ns = () => Number(process.hrtime.bigint());
console.log(`N=${N} vectors, ${DIMS} dims, ${QUERIES} queries, k=${K}, cosine distance, ${MODE} data\n`);

// ── build ──
const items = Array.from({ length: N }, (_, i) => ({ id: i + 1, metadata: '', category: '', emb: point() }));
const bf = new BruteForce(), hnsw = new HNSW(16, 200);
let t = ns();
for (const it of items) bf.insert(it);
const bfBuild = (ns() - t) / 1e6;
t = ns();
for (const it of items) hnsw.insert(it, cosine);
const hnswBuild = (ns() - t) / 1e6;
console.log(`Build time: brute force ${bfBuild.toFixed(0)} ms, HNSW ${(hnswBuild / 1000).toFixed(1)} s\n`);

// ── queries: new points that are not in the index ──
const queries = Array.from({ length: QUERIES }, point);
t = ns();
const truth = queries.map(q => bf.knn(q, K, cosine).map(r => r[1]));
const bfMs = (ns() - t) / 1e6 / QUERIES;

console.log('| ef (search width) | recall@' + K + ' | avg query | speed-up vs brute force |');
console.log('|---|---|---|---|');
for (const ef of [10, 20, 50, 100, 200]) {
  let hits = 0;
  t = ns();
  const found = queries.map(q => hnsw.knn(q, K, ef, cosine));
  const ms = (ns() - t) / 1e6 / QUERIES;
  found.forEach((res, i) => { const want = new Set(truth[i]); hits += res.filter(r => want.has(r[1])).length; });
  const recall = (hits / (QUERIES * K)) * 100;
  console.log(`| ${ef}${ef === 50 ? ' (server default)' : ''} | ${recall.toFixed(1)}% | ${ms.toFixed(3)} ms | ${(bfMs / ms).toFixed(1)}x |`);
}
console.log(`\nBrute force: ${bfMs.toFixed(3)} ms per query (exact, 100% recall)`);