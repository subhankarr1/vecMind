const fs = require('fs');

// ---------- 1. prepare the text (same as prep.js) ----------
const text = fs.readFileSync('corpus.txt', 'utf8').toLowerCase();
const words = text.match(/[a-z']+/g) || [];
const counts = new Map();
for (const w of words) counts.set(w, (counts.get(w) || 0) + 1);
const wordToId = new Map(), idToWord = [], freq = [];
for (const [w, c] of counts) if (c >= 3) { wordToId.set(w, idToWord.length); idToWord.push(w); freq.push(c); }
const data = words.filter(w => wordToId.has(w)).map(w => wordToId.get(w));
const V = idToWord.length;
console.log('words:', data.length, ' vocab:', V);

// ---------- 2. settings ----------
const DIM = 50;       // numbers per word
const WINDOW = 3;     // how many neighbours on each side
const NEG = 5;        // random wrong words per pair
const EPOCHS = 30;    // passes over the text
const LR0 = 0.025;    // learning speed

// ---------- 3. the two tables of numbers ----------
const rnd = () => Math.random() - 0.5;
const In = new Float32Array(V * DIM).map(() => rnd() / DIM);  // the word vectors we want
const Out = new Float32Array(V * DIM);                        // helper table, starts at zero

// table for picking random wrong words (common words are picked more often)
const TABLE_SIZE = 1000000, table = new Int32Array(TABLE_SIZE);
let total = 0; for (const f of freq) total += Math.pow(f, 0.75);
let id = 0, acc = Math.pow(freq[0], 0.75) / total;
for (let i = 0; i < TABLE_SIZE; i++) {
    table[i] = id;
    if (i / TABLE_SIZE > acc && id < V - 1) { id++; acc += Math.pow(freq[id], 0.75) / total; }
}

// ---------- 4. training ----------
const sigmoid = x => 1 / (1 + Math.exp(-Math.max(-10, Math.min(10, x))));
const steps = EPOCHS * data.length;
let done = 0;
const t0 = Date.now();

for (let ep = 0; ep < EPOCHS; ep++) {
    let loss = 0, n = 0;
    for (let i = 0; i < data.length; i++) {
        const lr = Math.max(LR0 * 0.0001, LR0 * (1 - done / steps));
        done++;
        const center = data[i];
        const win = 1 + Math.floor(Math.random() * WINDOW);   // random window size
        for (let j = Math.max(0, i - win); j <= Math.min(data.length - 1, i + win); j++) {
            if (j === i) continue;
            const c = data[j] * DIM;                      // the context word
            const grad = new Float32Array(DIM);
            for (let d = 0; d <= NEG; d++) {
                let target, label;
                if (d === 0) { target = center; label = 1; }              // real neighbour
                else { target = table[Math.floor(Math.random() * TABLE_SIZE)]; label = 0; if (target === center) continue; }
                const o = target * DIM;
                let dot = 0;
                for (let k = 0; k < DIM; k++) dot += In[c + k] * Out[o + k];
                const p = sigmoid(dot);
                const g = (label - p) * lr;
                for (let k = 0; k < DIM; k++) { grad[k] += g * Out[o + k]; Out[o + k] += g * In[c + k]; }
                loss += -Math.log(label ? p + 1e-9 : 1 - p + 1e-9); n++;
            }
            for (let k = 0; k < DIM; k++) In[c + k] += grad[k];
        }
    }
    console.log(`epoch ${ep + 1}/${EPOCHS}  loss ${(loss / n).toFixed(4)}  (${((Date.now() - t0) / 1000).toFixed(0)}s)`);
}

// ---------- 5. save ----------
const vectors = [];
for (let i = 0; i < V; i++) vectors.push(Array.from(In.slice(i * DIM, (i + 1) * DIM)).map(x => +x.toFixed(5)));
fs.writeFileSync('vectors.json', JSON.stringify({ dim: DIM, words: idToWord, vectors }));
console.log('saved vectors.json');

// ---------- 6. test: nearest words ----------
const cosine = (a, b) => {
    let d = 0, x = 0, y = 0;
    for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; x += a[i] * a[i]; y += b[i] * b[i]; }
    return d / (Math.sqrt(x * y) + 1e-9);
};
function nearest(word, k = 6) {
    if (!wordToId.has(word)) return null;
    const v = vectors[wordToId.get(word)];
    return vectors.map((u, i) => [cosine(v, u), idToWord[i]])
        .filter(x => x[1] !== word).sort((a, b) => b[0] - a[0]).slice(0, k)
        .map(x => `${x[1]} (${x[0].toFixed(2)})`).join(', ');
}
for (const w of ['king', 'love', 'death', 'father', 'sword', 'night', 'lord']) {
    const r = nearest(w);
    if (r) console.log(w, '->', r);
}