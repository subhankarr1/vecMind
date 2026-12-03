import express from 'express';
import fs from 'fs';
import crypto from 'crypto';
import path from 'path';
import { fileURLToPath } from 'url';
import { createRequire } from 'module';
const require = createRequire(import.meta.url);
const { embed: word2vecEmbed, dim: word2vecDims } = require('../word2vec/embed.js');

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DIMS = 16; // demo vectors; document embeddings use the Word2Vec model
const WORD2VEC_MODEL = 'Word2Vec (word2vec/vectors.json)';
const WORD2VEC_VOCAB_ERROR = 'None of the text words are in the Word2Vec vocabulary. Use text related to the training corpus or retrain with a broader corpus.';

// =====================================================================
//  DISTANCE METRICS
// =====================================================================

const euclidean = (a, b) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; s += d * d; }
  return Math.sqrt(s);
};
const cosine = (a, b) => {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  if (na < 1e-9 || nb < 1e-9) return 1;
  return 1 - dot / (Math.sqrt(na) * Math.sqrt(nb));
};
const manhattan = (a, b) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]);
  return s;
};
// KD-tree pruning (|axis diff| <= dist) is only valid for these two metrics.
euclidean.prunable = true;
manhattan.prunable = true;

const getDistFn = m => (m === 'cosine' ? cosine : m === 'manhattan' ? manhattan : euclidean);

// =====================================================================
//  BINARY HEAP  (items are [priority, id]; comparator decides min/max)
// =====================================================================

class Heap {
  constructor(cmp = (a, b) => a[0] - b[0]) { this.a = []; this.cmp = cmp; }
  get size() { return this.a.length; }
  peek() { return this.a[0]; }
  push(x) {
    const a = this.a; a.push(x);
    let i = a.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (this.cmp(a[i], a[p]) >= 0) break;
      [a[i], a[p]] = [a[p], a[i]]; i = p;
    }
  }
  pop() {
    const a = this.a, top = a[0], last = a.pop();
    if (a.length) {
      a[0] = last;
      let i = 0;
      for (; ;) {
        const l = 2 * i + 1, r = l + 1;
        let m = i;
        if (l < a.length && this.cmp(a[l], a[m]) < 0) m = l;
        if (r < a.length && this.cmp(a[r], a[m]) < 0) m = r;
        if (m === i) break;
        [a[i], a[m]] = [a[m], a[i]]; i = m;
      }
    }
    return top;
  }
}
const minHeap = () => new Heap((a, b) => a[0] - b[0]);
const maxHeap = () => new Heap((a, b) => b[0] - a[0]);

// =====================================================================
//  BRUTE FORCE
// =====================================================================

class BruteForce {
  constructor() { this.items = []; }
  insert(v) { this.items.push(v); }
  knn(q, k, dist) {
    const r = this.items.map(v => [dist(q, v.emb), v.id]);
    r.sort((x, y) => x[0] - y[0]);
    return r.slice(0, k);
  }
  remove(id) { this.items = this.items.filter(v => v.id !== id); }
}

// =====================================================================
//  KD-TREE
// =====================================================================

class KDTree {
  constructor(dims) { this.dims = dims; this.root = null; }

  insert(v) {
    const node = { item: v, left: null, right: null };
    if (!this.root) { this.root = node; return; }
    let cur = this.root, d = 0;
    for (; ;) {
      const ax = d % this.dims;
      if (v.emb[ax] < cur.item.emb[ax]) {
        if (!cur.left) { cur.left = node; return; }
        cur = cur.left;
      } else {
        if (!cur.right) { cur.right = node; return; }
        cur = cur.right;
      }
      d++;
    }
  }

  _knn(n, q, k, d, dist, heap) {
    if (!n) return;
    const dn = dist(q, n.item.emb);
    if (heap.size < k || dn < heap.peek()[0]) {
      heap.push([dn, n.item.id]);
      if (heap.size > k) heap.pop();
    }
    const ax = d % this.dims;
    const diff = q[ax] - n.item.emb[ax];
    const closer = diff < 0 ? n.left : n.right;
    const farther = diff < 0 ? n.right : n.left;
    this._knn(closer, q, k, d + 1, dist, heap);
    // Only prune with the axis distance when the metric allows it
    // (the original C++ pruned for every metric, which is wrong for cosine).
    if (heap.size < k || !dist.prunable || Math.abs(diff) < heap.peek()[0])
      this._knn(farther, q, k, d + 1, dist, heap);
  }

  knn(q, k, dist) {
    const heap = maxHeap();
    this._knn(this.root, q, k, 0, dist, heap);
    return heap.a.slice().sort((x, y) => x[0] - y[0]);
  }

  rebuild(items) {
    this.root = null;
    for (const v of items) this.insert(v);
  }
}

// =====================================================================
//  HNSW
// =====================================================================

function mulberry32(seed) {
  return function () {
    seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

class HNSW {
  constructor(M = 16, efBuild = 200) {
    this.M = M; this.M0 = 2 * M; this.efBuild = efBuild;
    this.mL = 1 / Math.log(M);
    this.G = new Map();
    this.topLayer = -1;
    this.entryPt = -1;
    this.rng = mulberry32(42);
  }

  randLevel() { return Math.floor(-Math.log(1 - this.rng()) * this.mL); }

  searchLayer(q, ep, ef, lyr, dist) {
    const vis = new Set([ep]);
    const cands = minHeap();
    const found = maxHeap();
    const d0 = dist(q, this.G.get(ep).item.emb);
    cands.push([d0, ep]); found.push([d0, ep]);

    while (cands.size) {
      const [cd, cid] = cands.pop();
      if (found.size >= ef && cd > found.peek()[0]) break;
      const nbrs = this.G.get(cid).nbrs[lyr];
      if (!nbrs) continue;
      for (const nid of nbrs) {
        if (vis.has(nid) || !this.G.has(nid)) continue;
        vis.add(nid);
        const nd = dist(q, this.G.get(nid).item.emb);
        if (found.size < ef || nd < found.peek()[0]) {
          cands.push([nd, nid]); found.push([nd, nid]);
          if (found.size > ef) found.pop();
        }
      }
    }
    return found.a.slice().sort((x, y) => x[0] - y[0]);
  }

  // Keep a candidate only if it is closer to the query than to every neighbour already kept
  // (HNSW paper, algorithm 4). This spreads links out instead of letting them all point into
  // one tight cluster, which is what keeps different clusters connected.
  selectNeighbors(cands, maxM, dist) {   // cands: [[distance to query, id]], closest first
    const keep = [];
    for (const [dq, cid] of cands) {
      if (keep.length >= maxM) break;
      const e = this.G.get(cid).item.emb;
      if (keep.every(s => dist(e, this.G.get(s).item.emb) >= dq)) keep.push(cid);
    }
    for (const [, cid] of cands) {       // top up with the closest ones that were skipped
      if (keep.length >= maxM) break;
      if (!keep.includes(cid)) keep.push(cid);
    }
    return keep;
  }

  insert(item, dist) {
    const id = item.id, lvl = this.randLevel();
    this.G.set(id, { item, maxLyr: lvl, nbrs: Array.from({ length: lvl + 1 }, () => []) });
    if (this.entryPt === -1) { this.entryPt = id; this.topLayer = lvl; return; }

    let ep = this.entryPt;
    for (let lc = this.topLayer; lc > lvl; lc--) {
      const W = this.searchLayer(item.emb, ep, 1, lc, dist);
      if (W.length) ep = W[0][1];
    }
    for (let lc = Math.min(this.topLayer, lvl); lc >= 0; lc--) {
      const W = this.searchLayer(item.emb, ep, this.efBuild, lc, dist);
      const maxM = lc === 0 ? this.M0 : this.M;
      const sel = this.selectNeighbors(W.filter(x => x[1] !== id), maxM, dist);
      this.G.get(id).nbrs[lc] = sel;

      for (const nid of sel) {
        const n = this.G.get(nid);
        if (!n) continue;
        while (n.nbrs.length <= lc) n.nbrs.push([]);
        const conn = n.nbrs[lc];
        conn.push(id);
        if (conn.length > maxM) {
          const ds = conn.filter(c => this.G.has(c))
            .map(c => [dist(n.item.emb, this.G.get(c).item.emb), c])
            .sort((a, b) => a[0] - b[0]);
          n.nbrs[lc] = this.selectNeighbors(ds, maxM, dist);
        }
      }
      const first = W.find(x => x[1] !== id);
      if (first) ep = first[1];
    }
    if (lvl > this.topLayer) { this.topLayer = lvl; this.entryPt = id; }
  }

  knn(q, k, ef, dist) {
    if (this.entryPt === -1) return [];
    let ep = this.entryPt;
    for (let lc = this.topLayer; lc > 0; lc--) {
      const W = this.searchLayer(q, ep, 1, lc, dist);
      if (W.length) ep = W[0][1];
    }
    return this.searchLayer(q, ep, Math.max(ef, k), 0, dist).slice(0, k);
  }

  remove(id) {
    if (!this.G.has(id)) return;
    for (const n of this.G.values()) n.nbrs = n.nbrs.map(l => l.filter(x => x !== id));
    this.G.delete(id);
    if (this.entryPt === id) {
      // pick the node with the highest layer as the new entry point
      let best = -1, bestLvl = -1;
      for (const [nid, n] of this.G) if (n.maxLyr > bestLvl) { best = nid; bestLvl = n.maxLyr; }
      this.entryPt = best;
      this.topLayer = best === -1 ? -1 : bestLvl;
    }
  }

  getInfo() {
    const maxL = Math.max(this.topLayer + 1, 1);
    const nodesPerLayer = new Array(maxL).fill(0);
    const edgesPerLayer = new Array(maxL).fill(0);
    const nodes = [], edges = [];
    for (const [id, nd] of this.G) {
      nodes.push({ id, metadata: nd.item.metadata, category: nd.item.category, maxLyr: nd.maxLyr });
      for (let lc = 0; lc <= nd.maxLyr && lc < maxL; lc++) {
        nodesPerLayer[lc]++;
        for (const nid of nd.nbrs[lc] || [])
          if (id < nid) { edgesPerLayer[lc]++; edges.push({ src: id, dst: nid, lyr: lc }); }
      }
    }
    return { topLayer: this.topLayer, nodeCount: this.G.size, nodesPerLayer, edgesPerLayer, nodes, edges };
  }

  get size() { return this.G.size; }
}

// =====================================================================
//  VECTOR DATABASE (demo 16D index)
// =====================================================================

const nowUs = () => Number(process.hrtime.bigint() / 1000n);

class VectorDB {
  constructor(dims) {
    this.dims = dims;
    this.store = new Map();
    this.bf = new BruteForce();
    this.kdt = new KDTree(dims);
    this.hnsw = new HNSW(16, 200);
    this.nextId = 1;
  }

  insert(metadata, category, emb, dist = cosine) {
    const v = { id: this.nextId++, metadata, category, emb };
    this.store.set(v.id, v);
    this.bf.insert(v); this.kdt.insert(v); this.hnsw.insert(v, dist);
    return v.id;
  }

  // re-add an item that was saved to disk, keeping its original id
  restore(v) {
    this.store.set(v.id, v);
    this.bf.insert(v); this.kdt.insert(v); this.hnsw.insert(v, cosine);
    this.nextId = Math.max(this.nextId, v.id + 1);
  }

  remove(id) {
    if (!this.store.has(id)) return false;
    this.store.delete(id);
    this.bf.remove(id);
    this.hnsw.remove(id);
    this.kdt.rebuild([...this.store.values()]);
    return true;
  }

  search(q, k, metric, algo) {
    const dfn = getDistFn(metric);
    const t0 = nowUs();
    let raw;
    if (algo === 'bruteforce') raw = this.bf.knn(q, k, dfn);
    else if (algo === 'kdtree') raw = this.kdt.knn(q, k, dfn);
    else raw = this.hnsw.knn(q, k, 50, dfn);
    const us = nowUs() - t0;

    const hits = [];
    for (const [dist, id] of raw) {
      const v = this.store.get(id);
      if (v) hits.push({ id, metadata: v.metadata, category: v.category, embedding: v.emb, distance: dist });
    }
    return { hits, us, algo, metric };
  }

  benchmark(q, k, metric) {
    const dfn = getDistFn(metric);
    const time = fn => { const t = nowUs(); fn(); return nowUs() - t; };
    return {
      bfUs: time(() => this.bf.knn(q, k, dfn)),
      kdUs: time(() => this.kdt.knn(q, k, dfn)),
      hnswUs: time(() => this.hnsw.knn(q, k, 50, dfn)),
      n: this.store.size,
    };
  }

  all() { return [...this.store.values()]; }
  hnswInfo() { return this.hnsw.getInfo(); }
  get size() { return this.store.size; }
}

// =====================================================================
//  TEXT CHUNKER
// =====================================================================

function chunkText(text, chunkWords = 250, overlapWords = 30) {
  const words = text.split(/\s+/).filter(Boolean);
  if (!words.length) return [];
  if (words.length <= chunkWords) return [text];
  const chunks = [];
  const step = chunkWords - overlapWords;
  for (let i = 0; i < words.length; i += step) {
    const end = Math.min(i + chunkWords, words.length);
    chunks.push(words.slice(i, end).join(' '));
    if (end === words.length) break;
  }
  return chunks;
}

// =====================================================================
//  OLLAMA CLIENT (generation only)
//  Model:   ollama pull llama3.2
// =====================================================================

class OllamaClient {
  constructor(host = '127.0.0.1', port = 11434) {
    this.base = `http://${host}:${port}`;
    this.genModel = 'llama3.2';
  }

  async isAvailable() {
    try {
      const r = await fetch(`${this.base}/api/tags`, { signal: AbortSignal.timeout(2000) });
      return r.ok;
    } catch { return false; }
  }

  async generate(prompt) {
    try {
      const r = await fetch(`${this.base}/api/generate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model: this.genModel, prompt, stream: false }),
        signal: AbortSignal.timeout(180000),
      });
      if (!r.ok) return 'ERROR: Ollama unavailable. Run: ollama serve';
      return (await r.json()).response ?? '';
    } catch { return 'ERROR: Ollama unavailable. Run: ollama serve'; }
  }
}

function embedWithWord2Vec(text) {
  try {
    return word2vecEmbed(text);
  } catch (error) {
    if (error instanceof Error && error.message === 'No known words found') return null;
    throw error;
  }
}

// =====================================================================
//  DOCUMENT DATABASE (HNSW over Word2Vec embeddings)
// =====================================================================

class DocumentDB {
  constructor() {
    this.store = new Map();
    this.hnsw = new HNSW(16, 200);
    this.bf = new BruteForce();
    this.nextId = 1;
    this.dims = 0;
  }

  insert(title, text, emb) {
    if (this.dims === 0) this.dims = emb.length;
    const item = { id: this.nextId++, title, text, emb };
    this.store.set(item.id, item);
    const vi = { id: item.id, metadata: title, category: 'doc', emb };
    this.hnsw.insert(vi, cosine);
    this.bf.insert(vi);
    return item.id;
  }

  // re-add a chunk that was saved to disk, keeping its original id
  restore(item) {
    if (this.dims === 0) this.dims = item.emb.length;
    this.store.set(item.id, item);
    const vi = { id: item.id, metadata: item.title, category: 'doc', emb: item.emb };
    this.hnsw.insert(vi, cosine);
    this.bf.insert(vi);
    this.nextId = Math.max(this.nextId, item.id + 1);
  }

  // returns [{distance, item}]
  search(q, k, maxDist = 0.7) {
    if (!this.store.size) return [];
    const raw = this.store.size < 10 ? this.bf.knn(q, k, cosine) : this.hnsw.knn(q, k, 50, cosine);
    const out = [];
    for (const [d, id] of raw) {
      const item = this.store.get(id);
      if (item && d <= maxDist) out.push({ distance: d, item });
    }
    return out;
  }

  remove(id) {
    if (!this.store.has(id)) return false;
    this.store.delete(id); this.hnsw.remove(id); this.bf.remove(id);
    return true;
  }

  all() { return [...this.store.values()]; }
  get size() { return this.store.size; }
}

// =====================================================================
//  DEMO DATA (16D categorical vectors)
//  Dims 0-3: CS | 4-7: Math | 8-11: Food | 12-15: Sports
// =====================================================================

const DEMO = [
  ['Football: tackles touchdowns field goals and strategy', 'sports', [0.07, 0.09, 0.06, 0.08, 0.09, 0.07, 0.10, 0.08, 0.07, 0.09, 0.08, 0.07, 0.87, 0.89, 0.82, 0.76]],
  ['Tennis: racket volleys groundstrokes and Wimbledon serves', 'sports', [0.08, 0.06, 0.09, 0.07, 0.07, 0.08, 0.06, 0.09, 0.09, 0.06, 0.07, 0.08, 0.83, 0.80, 0.88, 0.82]],
  ['Chess: openings endgames tactics strategic board game', 'sports', [0.25, 0.20, 0.22, 0.18, 0.22, 0.18, 0.20, 0.15, 0.06, 0.08, 0.07, 0.09, 0.80, 0.84, 0.78, 0.90]],
  ['Swimming: butterfly freestyle backstroke Olympic competition', 'sports', [0.06, 0.08, 0.07, 0.09, 0.08, 0.06, 0.09, 0.07, 0.10, 0.08, 0.06, 0.07, 0.85, 0.82, 0.86, 0.80]],
];

function loadDemo(db) {
  for (const [meta, cat, emb] of DEMO) db.insert(meta, cat, emb, cosine);
}

// =====================================================================
//  HTTP SERVER
// =====================================================================

const parseVec = s => String(s ?? '').split(',').map(Number).filter(Number.isFinite);
const parseK = (v, def = 5) => { const n = parseInt(v, 10); return Number.isFinite(n) && n > 0 ? n : def; };

const db = new VectorDB(DIMS);
const docDB = new DocumentDB();
const ollama = new OllamaClient();

// =====================================================================
//  PERSISTENCE  (saved to ./data so a restart keeps everything)
// =====================================================================

const DATA_DIR = path.join(__dirname, 'data');
const VEC_FILE = path.join(DATA_DIR, 'vectors.json');
const DOC_FILE = path.join(DATA_DIR, 'docs.json');
fs.mkdirSync(DATA_DIR, { recursive: true });

const readJSON = f => { try { return JSON.parse(fs.readFileSync(f, 'utf8')); } catch { return null; } };

function saveJSON(file, data) {
  try {
    const tmp = file + '.tmp';
    fs.writeFileSync(tmp, JSON.stringify(data));
    fs.renameSync(tmp, file); // write then rename, so a crash can't leave a half-written file
  } catch (e) { console.error('Save failed:', e.message); }
}
const saveVec = () => saveJSON(VEC_FILE, { nextId: db.nextId, items: db.all() });
const saveDocs = () => saveJSON(DOC_FILE, {
  embedModel: WORD2VEC_MODEL, dims: docDB.dims, nextId: docDB.nextId, items: docDB.all(),
});

// demo / map vectors
const savedVec = readJSON(VEC_FILE);
if (savedVec && Array.isArray(savedVec.items)) {
  savedVec.items.sort((a, b) => a.id - b.id).forEach(v => db.restore(v));
  db.nextId = Math.max(db.nextId, savedVec.nextId || 1);
} else {
  loadDemo(db);   // first run: load the 20 demo items and save them
  saveVec();
}

// document chunks
const savedDocs = readJSON(DOC_FILE);
if (savedDocs && Array.isArray(savedDocs.items)) {
  if (word2vecDims && savedDocs.dims && savedDocs.dims !== word2vecDims) {
    // embedder changed (e.g. retrained with a different size): old vectors would give garbage results
    const stale = path.join(DATA_DIR, 'docs.stale.json');
    fs.renameSync(DOC_FILE, stale);
    console.warn(`Saved documents used ${savedDocs.dims}D vectors but the model now gives ${word2vecDims}D.`);
    console.warn(`Moved them to ${stale}. Re-insert your documents.`);
  } else {
    savedDocs.items.sort((a, b) => a.id - b.id).forEach(d => docDB.restore(d));
    docDB.nextId = Math.max(docDB.nextId, savedDocs.nextId || 1);
  }
}

const app = express();
app.use(express.json({ limit: '20mb' }));
// ── SECURITY ──────────────────────────────────────────────────────
// 1. Only pages served from this computer (localhost) may call the API from a browser.
//    Before, any website you opened could read or delete your documents.
app.use((req, res, next) => {
  const origin = req.headers.origin;
  if (origin && /^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/.test(origin)) {
    res.set({
      'Access-Control-Allow-Origin': origin,
      'Access-Control-Allow-Methods': 'GET, POST, DELETE, OPTIONS',
      'Access-Control-Allow-Headers': 'Content-Type',
      'Vary': 'Origin',
    });
  }
  if (req.method === 'OPTIONS') return res.sendStatus(204);
  next();
});

// 2. Optional password (HTTP Basic). Off unless you start the server with APP_PASSWORD set.
//    Only use it behind HTTPS, because plain HTTP sends the password in readable form.
const APP_PASSWORD = process.env.APP_PASSWORD;
const safeEqual = (a, b) => {
  const x = Buffer.from(a), y = Buffer.from(b);
  return x.length === y.length && crypto.timingSafeEqual(x, y);
};
app.use((req, res, next) => {
  if (!APP_PASSWORD) return next();
  const [type, b64] = (req.headers.authorization || '').split(' ');
  const given = Buffer.from(b64 || '', 'base64').toString().split(':').slice(1).join(':');
  if (type === 'Basic' && safeEqual(given, APP_PASSWORD)) return next();
  res.set('WWW-Authenticate', 'Basic realm="vectordb"').status(401).send('Password required');
});

// ── DEMO VECTOR ENDPOINTS ─────────────────────────────────────────

app.get('/search', (req, res) => {
  const q = parseVec(req.query.v);
  if (q.length !== DIMS) return res.json({ error: `need ${DIMS}D vector` });
  const k = parseK(req.query.k);
  const metric = req.query.metric || 'cosine';
  const algo = req.query.algo || 'hnsw';
  const out = db.search(q, k, metric, algo);
  res.json({ results: out.hits, latencyUs: out.us, algo: out.algo, metric: out.metric });
});

app.post('/insert', (req, res) => {
  const { metadata, category = '', embedding } = req.body || {};
  if (!metadata || !Array.isArray(embedding) || embedding.length !== DIMS || !embedding.every(Number.isFinite))
    return res.json({ error: 'invalid body' });
  const id = db.insert(metadata, category, embedding.map(Number), cosine);
  saveVec();
  res.json({ id });
});

app.delete('/delete/:id', (req, res) => {
  const ok = db.remove(parseInt(req.params.id, 10));
  if (ok) saveVec();
  res.json({ ok });
});

app.get('/items', (req, res) => {
  res.json(db.all().map(v => ({ id: v.id, metadata: v.metadata, category: v.category, embedding: v.emb })));
});

app.get('/benchmark', (req, res) => {
  const q = parseVec(req.query.v);
  if (q.length !== DIMS) return res.json({ error: `need ${DIMS}D vector` });
  const b = db.benchmark(q, parseK(req.query.k), req.query.metric || 'cosine');
  res.json({ bruteforceUs: b.bfUs, kdtreeUs: b.kdUs, hnswUs: b.hnswUs, itemCount: b.n });
});

app.get('/hnsw-info', (req, res) => res.json(db.hnswInfo()));

// ── DOCUMENT + RAG ENDPOINTS ──────────────────────────────────────

app.post('/doc/insert', async (req, res) => {
  const { title, text } = req.body || {};
  if (!title || !text) return res.json({ error: 'need title and text' });

  const chunks = chunkText(text, 250, 30);
  const embeddings = [];
  for (const chunk of chunks) {
    const emb = embedWithWord2Vec(chunk);
    if (!emb) return res.status(422).json({ error: WORD2VEC_VOCAB_ERROR });
    embeddings.push(emb);
  }

  const ids = [];
  for (let i = 0; i < chunks.length; i++) {
    const chunkTitle = chunks.length > 1 ? `${title} [${i + 1}/${chunks.length}]` : title;
    ids.push(docDB.insert(chunkTitle, chunks[i], embeddings[i]));
  }
  saveDocs();
  res.json({ ids, chunks: chunks.length, dims: docDB.dims });
});

app.delete('/doc/delete/:id', (req, res) => {
  const ok = docDB.remove(parseInt(req.params.id, 10));
  if (ok) saveDocs();
  res.json({ ok });
});

app.get('/doc/list', (req, res) => {
  res.json(docDB.all().map(d => ({
    id: d.id,
    title: d.title,
    preview: d.text.length > 120 ? d.text.slice(0, 120) + '…' : d.text,
    words: d.text.split(/\s+/).filter(Boolean).length,
  })));
});

app.post('/doc/search', async (req, res) => {
  const { question, k = 3 } = req.body || {};
  if (!question) return res.json({ error: 'need question' });
  const qEmb = embedWithWord2Vec(question);
  if (!qEmb) return res.status(422).json({ error: WORD2VEC_VOCAB_ERROR });
  const hits = docDB.search(qEmb, k);
  res.json({ contexts: hits.map(h => ({ id: h.item.id, title: h.item.title, distance: h.distance })) });
});

app.post('/doc/ask', async (req, res) => {
  const { question, k = 3 } = req.body || {};
  if (!question) return res.json({ error: 'need question' });

  const qEmb = embedWithWord2Vec(question);                  // 1. embed with the local Word2Vec model
  if (!qEmb) return res.status(422).json({ error: WORD2VEC_VOCAB_ERROR });

  const hits = docDB.search(qEmb, k);                        // 2. retrieve
  const ctx = hits.map((h, i) => `[${i + 1}] ${h.item.title}:\n${h.item.text}\n\n`).join('');

  const prompt =                                             // 3. prompt
    "You are a helpful assistant. Answer the user's question directly. " +
    'Use the provided context if it contains relevant information. ' +
    "If it doesn't, just use your own general knowledge. " +
    "IMPORTANT: Do NOT mention the 'context', 'provided text', or say things like 'the context doesn't mention'. " +
    'Just answer the question naturally.\n\n' +
    `Context:\n${ctx}Question: ${question}\n\nAnswer:`;

  const answer = await ollama.generate(prompt);              // 4. generate

  res.json({                                                 // 5. respond
    answer,
    model: ollama.genModel,
    contexts: hits.map(h => ({ id: h.item.id, title: h.item.title, text: h.item.text, distance: h.distance })),
    docCount: docDB.size,
  });
});

app.get('/status', async (req, res) => {
  res.json({
    ollamaAvailable: await ollama.isAvailable(),
    embedModel: WORD2VEC_MODEL,
    embedDims: word2vecDims,
    genModel: ollama.genModel,
    docCount: docDB.size,
    docDims: docDB.dims,
    demoDims: DIMS,
    demoCount: db.size,
  });
});

app.get('/stats', (req, res) => {
  res.json({
    count: db.size,
    dims: DIMS,
    algorithms: ['bruteforce', 'kdtree', 'hnsw'],
    metrics: ['euclidean', 'cosine', 'manhattan'],
  });
});

app.get('/', (req, res) => {
  res.sendFile('index.html', { root: __dirname }, err => { if (err) res.sendStatus(404); });
});

const PORT = process.env.PORT || 8080;
// 3. Listen on this computer only. Set HOST=0.0.0.0 only if you really want other devices to connect.
const HOST = process.env.HOST || '127.0.0.1';
app.listen(PORT, HOST, async () => {
  const up = await ollama.isAvailable();
  console.log('=== VectorDB Engine (Node) ===');
  console.log(`http://localhost:${PORT}  (listening on ${HOST}${APP_PASSWORD ? ', password required' : ', no password'})`);
  console.log(`Loaded from disk: ${db.size} vectors | ${docDB.size} document chunks  (folder: ${DATA_DIR})`);
  console.log(`Word2Vec embeddings: ${WORD2VEC_MODEL} (${word2vecDims}D)`);
  console.log(`Ollama generator: ${up ? `ONLINE (${ollama.genModel})` : 'OFFLINE (install from ollama.com)'}`);
});