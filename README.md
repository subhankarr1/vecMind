
A vector database built from scratch in **JavaScript**, with a browser interface, a Node.js/Express server, and a small retrieval-augmented question-answering (RAG) pipeline on top of it. It includes three nearest-neighbour search algorithms (brute force, KD-tree and HNSW), three distance metrics, a word2vec model trained from scratch, and a benchmark that measures how accurate and how fast the HNSW index is.

It is a learning project. The goal is to make every piece visible and explainable, not to compete with a production database.

## Contents

- [What it does](#what-it-does)
- [Project layout](#project-layout)
- [File-by-file reference](#file-by-file-reference)
- [Architecture](#architecture)
- [How the search algorithms work](#how-the-search-algorithms-work)
- [Benchmarks](#benchmarks)
- [The Word2Vec model](#the-word2vec-model)
- [Persistence and security](#persistence-and-security)
- [Run it](#run-it)
- [HTTP API](#http-api)
- [Try it](#try-it)
- [Troubleshooting](#troubleshooting)
- [Limitations and next steps](#limitations-and-next-steps)
- [Repository notes](#repository-notes)

## What it does

| Feature | Description |
|---|---|
| Three search algorithms | Brute force (exact), KD-tree, and HNSW (approximate, graph-based). |
| Three distance metrics | Cosine, Euclidean and Manhattan distance. |
| Interactive vector map | A 2D PCA projection of the stored vectors, with hover details, a query marker and highlighted neighbours. |
| Speed comparison | One click runs all three algorithms on the same query and compares their times. |
| HNSW graph view | Shows the number of nodes and edges in every layer of the graph. |
| Documents | Paste text; it is split into overlapping chunks and each chunk is embedded with the local Word2Vec model. |
| Ask AI (RAG) | Retrieves the closest chunks for a question and sends them with the question to a local LLM (Ollama, `llama3.2`). |
| Own embedding model | A skip-gram word2vec model with negative sampling, trained from scratch in `word2vec/train.js`. |
| Saved data | Vectors and documents are saved to `vectordb/data/` and reloaded on startup. |
| Local-only by default | The server listens on `127.0.0.1`, accepts browser calls only from localhost pages, and has an optional password. |
| Benchmark script | `benchmark.js` measures HNSW recall and speed-up against exact search. |

## Project layout

```text
Aimodel/
├── README.md
├── .gitignore
├── vectordb/
│   ├── server.js          Express server, search indexes, document store, RAG route, API
│   ├── index.html         Browser interface (HTML, CSS and JavaScript in one file)
│   ├── benchmark.js       HNSW vs brute-force recall and speed benchmark
│   ├── package.json       Package info and start script
│   ├── package-lock.json  Exact dependency versions
│   └── data/              Created automatically: saved vectors and documents (not committed)
│       ├── vectors.json
│       └── docs.json
└── word2vec/
    ├── corpus.txt         Training text (Shakespeare, about 202,000 words)
    ├── prep.js            Prints corpus and vocabulary statistics
    ├── train.js           Trains the model and writes vectors.json
    ├── vectors.json       The trained model: vocabulary and one vector per word
    ├── embed.js           Turns text into one normalized 50-number vector
    ├── similarity.js      Cosine similarity helper
    ├── evaluate.js        Shows nearest words and word-pair similarity
    ├── testEmbed.js       Sentence similarity check
    ├── testSimilarity.js  Second sentence similarity check
    ├── search.js          Command-line search over the saved documents
    └── documents.json     Sample sentences for experiments
```

## File-by-file reference

### `vectordb/`

| File | What it does |
|---|---|
| `server.js` | The whole backend. It contains the distance functions, a binary heap, the three search indexes (`BruteForce`, `KDTree`, `HNSW`), the `VectorDB` class for the 16-dimensional demo vectors, the text chunker, the `DocumentDB` class for the Word2Vec document index, the Ollama client, saving and loading, the security middleware, and every HTTP route. It also serves `index.html`. |
| `index.html` | The whole frontend. It draws the map on a canvas, runs the PCA projection, turns demo query text into 16 numbers, calls the API, and renders results, charts, documents and the chat. It follows the system light or dark theme. |
| `benchmark.js` | Reads the `BruteForce` and `HNSW` classes straight out of `server.js` (so there is one copy of the code), builds a large random dataset, and prints recall and speed-up for several search widths. |
| `package.json` | Declares the one dependency (Express 4), the `npm start` script, and `"type": "module"` so `server.js` and `benchmark.js` use `import`. |
| `package-lock.json` | Pins exact dependency versions. Commit it. |
| `data/vectors.json` | Saved demo vectors and the dots that represent documents on the map. Created by the server. |
| `data/docs.json` | Saved document chunks with their 50-number embeddings. Created by the server. |

### `word2vec/`

These scripts use CommonJS (`require`) and read files relative to their own folder, except `train.js` and `prep.js`, which read `corpus.txt` from the **current working directory**. Run them from inside `word2vec/`.

| File | What it does | How to run |
|---|---|---|
| `corpus.txt` | The text the model learns from. Its vocabulary decides which words the model knows. | n/a |
| `prep.js` | Tokenizes the corpus, keeps words seen at least 3 times, and prints total words, vocabulary size and a token sample. Writes nothing. | `node prep.js` |
| `train.js` | Trains the skip-gram model (50 dimensions, 30 epochs) and writes `vectors.json`. Prints the loss per epoch and the nearest words for a few test words. | `node train.js` |
| `vectors.json` | The trained model: `{ "dim": 50, "words": [...], "vectors": [[...], ...] }`. `vectors[i]` belongs to `words[i]`. | n/a |
| `embed.js` | Loads `vectors.json`, drops common stop-words, averages the vectors of the remaining known words, and normalizes the result to length 1. Exports `embed(text)` and `dim`. The server imports it. | used by the server |
| `similarity.js` | Cosine similarity between two vectors. | used by the scripts |
| `evaluate.js` | Prints the 10 nearest words to a word, and optionally the similarity of two words. | `node evaluate.js king prince` |
| `testEmbed.js` | Compares two sentence pairs and prints their similarity. | `node testEmbed.js` |
| `testSimilarity.js` | Compares three sentences and prints their similarities. | `node testSimilarity.js` |
| `search.js` | Embeds a question and ranks the chunks stored in `../vectordb/data/docs.json`, so you can check retrieval without the browser. | `node search.js "who is the king"` |
| `documents.json` | Short sample sentences for experiments. | n/a |

## Architecture

```text
┌────────────────────────────┐        HTTP (JSON)        ┌─────────────────────────────────────┐
│ Browser: index.html        │ ◄──────────────────────► │ Node.js server: server.js (Express)  │
│  • PCA map (canvas)        │                           │                                      │
│  • demo query → 16 numbers │                           │  Demo index (16-D)                   │
│  • documents, chat         │                           │   ├─ BruteForce                      │
└────────────────────────────┘                           │   ├─ KDTree                          │
                                                         │   └─ HNSW                            │
                                                         │                                      │
                                                         │  Document index (50-D)               │
                                                         │   ├─ BruteForce  (fewer than 10)     │
                                                         │   └─ HNSW        (10 or more)        │
                                                         │                                      │
                                                         │  word2vec/embed.js ──► vectors.json  │
                                                         │  data/*.json  (saved on every change)│
                                                         └──────────────┬───────────────────────┘
                                                                        │ answer generation only
                                                                        ▼
                                                                Ollama (llama3.2)
```

### Two separate vector spaces

The app keeps two independent indexes. Their vectors must never be mixed.

| Index | Dimensions | Where the vectors come from | Used for |
|---|---:|---|---|
| Demo index | 16 | Hand-written demo vectors, plus a keyword-based text-to-vector function in `index.html` | The Search tab, the map, the benchmark and graph views |
| Document index | 50 | Averaged Word2Vec word vectors from `word2vec/vectors.json` | Document retrieval and Ask AI |

Each document also gets one 16-dimensional stand-in dot on the map, created by the keyword function. That dot is for display only; retrieval uses the 50-dimensional index.

### Demo search flow

```text
query text ──► keyword vectorizer (browser, 16 numbers) ──► GET /search ──► chosen index
                                                                               │
          result cards, latency, highlighted dots on the map ◄─── nearest items ┘
```

### Document and RAG flow

```text
INSERT   document ──► chunks (250 words, 30-word overlap) ──► embed.js (50-D) ──► DocumentDB ──► data/docs.json

ASK      question ──► embed.js (50-D) ──► nearest chunks (cosine) ──► prompt: chunks + question
                                                                              │
                                              answer + the chunks used ◄── Ollama llama3.2
```

If no stored chunk is close enough, the model still answers from its own knowledge, and the interface says so.

### Inside `server.js`

| Section | Contents |
|---|---|
| Distance metrics | `cosine`, `euclidean`, `manhattan`. The KD-tree may prune only for Euclidean and Manhattan. |
| Binary heap | A min-heap and max-heap used by the KD-tree and HNSW searches. |
| `BruteForce` | Compares the query with every item. |
| `KDTree` | A binary tree that splits on one dimension per level. |
| `HNSW` | The layered neighbour graph (see below). |
| `VectorDB` | Combines the three indexes for the 16-D demo data. |
| Chunker | Splits text into 250-word chunks with a 30-word overlap. |
| `OllamaClient` | Calls Ollama for answer generation only. |
| `DocumentDB` | Stores chunks and searches them with brute force below 10 chunks, HNSW from 10 chunks up (cosine distance, cutoff 0.7). |
| Persistence | Loads `data/*.json` on start and saves after every insert or delete. |
| Security | Localhost-only CORS, an optional password, and a localhost-only listener. |
| Routes | The HTTP API described below. |

## How the search algorithms work

**Brute force.** Measure the distance from the query to every stored vector, sort, and return the first K. It is always exact, but the work grows in step with the number of vectors.

**KD-tree.** Each tree level splits the points on one dimension. A search visits the closer side first and skips the other side when the splitting plane is farther away than the best results found so far. That skipping rule is valid for Euclidean and Manhattan distance but not for cosine distance, so for cosine the implementation checks both sides and is no faster than brute force.

**HNSW (Hierarchical Navigable Small World).** A layered graph in which every vector is a node linked to nearby nodes.

- Each node gets a random top layer. Few nodes reach the upper layers, so the top layers are sparse "highways" and layer 0 holds every node.
- A search enters at the top layer, repeatedly moves to the neighbour closest to the query, drops down a layer, and repeats. At layer 0 it widens the search to `ef` candidates and returns the best K.
- Parameters: `M = 16` links per node (32 on layer 0), construction width `efBuild = 200`, and a search width `ef = 50` in the server. A larger `ef` finds more true neighbours but is slower.
- **Neighbour selection.** When choosing a new node's links, a candidate is kept only if it is closer to the new node than to every neighbour already chosen (algorithm 4 in the HNSW paper). Simply taking the closest ones links tight clusters only to themselves and leaves them poorly connected to the rest of the graph. The benchmark exposed exactly that problem, and this rule fixed it (see below).
- HNSW is **approximate**: it can miss true neighbours. The benchmark measures how often.

## Benchmarks

`benchmark.js` compares HNSW with exact brute-force search.

### Method

| Setting | Value |
|---|---|
| Metric | Cosine distance |
| Vectors | 64 dimensions |
| Results per query | k = 10 |
| Queries | 200 new points that are not in the index |
| HNSW settings | `M = 16`, `efBuild = 200` |
| Search width | `ef` = 10, 20, 50, 100, 200 (the server uses 50) |
| Ground truth | Brute-force results for the same queries |
| Random numbers | Seeded, so a run is reproducible |
| Data | *Clustered*: 50 Gaussian clusters with noise 0.5 (closer to real embeddings). *Uniform*: plain Gaussian noise with no structure (the hardest case) |

**Recall@10** is the share of the true 10 nearest neighbours that HNSW returned, averaged over all queries. **Speed-up** is brute-force time per query divided by HNSW time per query. Times are measured on the author's machine in a single Node.js process, so absolute times depend on your hardware. Run the script to get your own numbers.

### Results: clustered data (10,000 vectors)

HNSW build time: 12.3 s. Brute force: 2.689 ms per query.

| ef (search width) | recall@10 | avg query | speed-up vs brute force |
|---|---|---|---|
| 10 | 97.9% | 0.084 ms | 32.2x |
| 20 | 99.7% | 0.186 ms | 14.5x |
| 50 (server default) | 100.0% | 0.233 ms | 11.6x |
| 100 | 100.0% | 0.347 ms | 7.7x |
| 200 | 100.0% | 0.604 ms | 4.5x |

### Results: uniform random data (20,000 vectors, hard case)

HNSW build time: 70.2 s. Brute force: 6.797 ms per query.

| ef (search width) | recall@10 | avg query | speed-up vs brute force |
|---|---|---|---|
| 10 | 33.6% | 0.262 ms | 26.0x |
| 20 | 49.2% | 0.369 ms | 18.4x |
| 50 (server default) | 73.8% | 0.728 ms | 9.3x |
| 100 | 89.1% | 1.355 ms | 5.0x |
| 200 | 97.2% | 2.664 ms | 2.6x |

### What the benchmark shows

- **Clustered data is the realistic case.** At the default width, HNSW returned all 10 true neighbours and was 11.6 times faster than exact search. Even at `ef = 10` it kept 97.9% recall at 32 times the speed.
- **Recall rises with the search width, as it should.** On structureless uniform data every approximate index struggles. Recall there reaches 97.2% only at `ef = 200`, where the speed-up shrinks to 2.6 times. For data like that, use a larger `ef` than the default.
- **The benchmark found a real bug.** An earlier version selected each node's links by simply taking the closest candidates. On clustered 10,000-vector data, recall stalled at about 72 to 74% for every `ef` (it should climb as `ef` grows), because clusters were poorly connected to each other. Switching to the neighbour-selection rule above raised recall to 97.9% to 100% on the same data.
- **Building the index is the weak spot.** The 10,000-vector build took 12.3 s and the 20,000-vector build took 70.2 s. The two runs use different data, so this is only a rough comparison, but build time clearly grows faster than the vector count. The server rebuilds the graph from the saved data at every start, so a very large collection would start slowly. Lowering `efBuild` (for example to 100) is the first thing to try, at some cost in recall.

### Reproduce

Run these from the `vectordb/` folder (it needs `server.js` beside it):

```bash
node benchmark.js                       # 10,000 clustered vectors, 64 dimensions, 200 queries
node benchmark.js 20000 64 200 uniform  # the hard case
node benchmark.js 50000 128 200         # larger data (the build takes a while)
```

The arguments are the number of vectors, the dimensions, the number of queries, and `clustered` or `uniform`.

## The Word2Vec model

### Training (`word2vec/train.js`)

A skip-gram model with negative sampling, written without any machine-learning library.

1. Read `corpus.txt`, lowercase it, and split it into tokens of letters and apostrophes.
2. Keep words that appear at least 3 times and give each an integer ID.
3. Create two tables of 50-number vectors: the input table (`In`, which becomes the saved model) and an output table used only during training.
4. For each word, take a random window of 1 to 3 words on each side. Each real neighbour pair is a positive example; for each one, sample 5 random "wrong" words as negatives. Sampling favours common words (frequency to the power 0.75).
5. Nudge the vectors with a sigmoid-based update and a learning rate that decays from 0.025 to near zero.
6. Repeat for 30 epochs, save the input vectors to `vectors.json`, and print the nearest words for a few test terms.

The trainer uses `Math.random()` without a fixed seed, so every run produces a different model. Back up a good `vectors.json` before retraining. The current model has 50 dimensions and a vocabulary of about 5,000 words.

### Embedding text (`word2vec/embed.js`)

1. Lowercase the text and split it into words.
2. Drop common stop-words such as "the" and "is" (if that leaves nothing, keep every word).
3. Look up each remaining word; unknown words are skipped.
4. Average the word vectors and normalize the result to length 1.
5. If no word is known, throw an error. The server turns this into a clear message.

This keeps no information about word order, and a word always has the same vector whatever its context.

## Persistence and security

### Saved data

The server writes `data/vectors.json` and `data/docs.json` after every insert or delete. It writes to a temporary file first and then renames it, so a crash cannot leave a half-written file. On start it loads both files; on the very first run it loads the built-in demo items.

Document vectors are only valid for the model that made them. If the model's dimension changes, the server moves `docs.json` to `docs.stale.json` and starts with no documents. **If you retrain with the same dimension, delete `data/docs.json` yourself and re-add your documents**, because the old vectors no longer match the new model.

To reset everything, stop the server and delete the `data/` folder.

### Security

The server is meant for use on your own computer.

- It listens on `127.0.0.1`, so other devices cannot connect. Set `HOST=0.0.0.0` only on a network you trust.
- Browser requests are allowed only from pages on `localhost` or `127.0.0.1`, so other websites cannot read or change your documents.
- An optional password (HTTP Basic) turns on when `APP_PASSWORD` is set. Use it only behind HTTPS, because plain HTTP sends the password in readable form. Never expose Ollama's port (11434).

## Run it

### Requirements

- **Node.js 18 or newer** (uses built-in `fetch`).
- **Ollama** with the `llama3.2` model, only for the generated answers in Ask AI. Search, document insertion and retrieval work without it.

### Install and start

```bash
cd vectordb
npm install
npm start
```

Open **http://localhost:8080**. Open the app through this address and not by double-clicking `index.html`, because the browser-call rule only allows localhost pages.

### Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | `8080` | Port to listen on. |
| `HOST` | `127.0.0.1` | Address to listen on. |
| `APP_PASSWORD` | not set | If set, every request needs this password (any username). |

Example (Windows Command Prompt): `set PORT=3000` and then `node server.js`.

### Optional: generated answers

```bash
ollama pull llama3.2
ollama serve        # only if Ollama is not already running
```

## HTTP API

The UI calls these routes; you can also call them yourself.

### Demo vectors (16-D)

| Method and path | Purpose |
|---|---|
| `GET /` | The browser interface. |
| `GET /stats` | Vector count, dimension, algorithms and metrics. |
| `GET /items` | All demo vectors with metadata, category and embedding. |
| `GET /search?v=...&k=5&metric=cosine&algo=hnsw` | Search. `v` is 16 comma-separated numbers; `metric` is `cosine`, `euclidean` or `manhattan`; `algo` is `hnsw`, `kdtree` or `bruteforce`. |
| `POST /insert` | Add a vector. Body: `{"metadata":"text","category":"cs","embedding":[16 numbers]}`. |
| `DELETE /delete/:id` | Remove a vector. |
| `GET /benchmark?v=...&k=5&metric=cosine` | Time the three algorithms on one query. |
| `GET /hnsw-info` | Nodes and edges per HNSW layer. |

### Documents and RAG (50-D)

| Method and path | Purpose |
|---|---|
| `GET /status` | Embedding model and size, Ollama availability, document count. |
| `POST /doc/insert` | Chunk, embed and store. Body: `{"title":"Notes","text":"..."}`. |
| `GET /doc/list` | Stored chunks with preview and word count. |
| `DELETE /doc/delete/:id` | Remove one chunk. |
| `POST /doc/search` | Retrieve matching chunks without generating an answer. Body: `{"question":"...","k":3}`. |
| `POST /doc/ask` | Retrieve and generate an answer. Body: `{"question":"...","k":3}`. |

Errors are returned as `{"error": "..."}`. A text with no words known to the model gets status 422.

## Try it

The model was trained on Shakespeare, so these use words it knows. In the **Documents** tab, add each document, then ask the questions in **Ask AI**.

| Title | Text |
|---|---|
| King and throne | The king sits upon his throne and rules the kingdom with his lords. When the king dies, the prince will be crowned king after him. |
| The feast | Bring bread and wine for the feast tonight. The cook has made supper with meat and fruit for all the guests. |
| The battle | The soldiers drew their swords and marched to the field of battle. The captain led the army against the enemy and many men died in the war. |
| Young love | The young lady loved the gentleman and swore her love to him in the garden at night. They promised to marry before the morning. |

Questions: "Who will rule the kingdom after the king dies?", "What food is served at the feast?", "Who fought in the war?", "Where did the lovers meet at night?"

You can also check retrieval without the browser: `node search.js "who fought in the war"` from the `word2vec/` folder.

## Troubleshooting

| Problem | Cause and fix |
|---|---|
| `EADDRINUSE: address already in use` | Another program uses the port. Stop it, or start on another port with `PORT=3000`. |
| The page shows "server offline" | The server is not running. Start it with `npm start`. |
| "None of the text words are in the Word2Vec vocabulary" | The text has no words the model knows. Use text related to the corpus, or retrain on a broader corpus. |
| Ask AI shows an Ollama error | Ollama is not running or `llama3.2` is not installed. Run `ollama serve` and `ollama pull llama3.2`. |
| The page loads but nothing works from a `file://` address | Open it through `http://localhost:8080` instead. |
| Strange results after retraining | The saved document vectors came from the old model. Delete `vectordb/data/docs.json` and add the documents again. |

## Limitations and next steps

- **Vocabulary.** The model only knows words from its training text. Modern or technical words (for example "cricket" or "JavaScript") are missing. Unknown words are skipped silently when other words in the text are known, so a text can be embedded from just a few of its words. Train on text that matches your documents.
- **Weak embeddings.** Averaging word vectors keeps no word order or context. Word2Vec vectors from a small corpus also tend to be crowded close together, which compresses similarity scores, so the cutoff of 0.7 in `DocumentDB.search` may need tuning. Subtracting the average word vector in `embed.js` is a cheap fix to try. Down-weighting very frequent words during training would also help.
- **Map accuracy.** Document dots on the map use a 16-dimensional keyword stand-in, not the real 50-dimensional embedding, so their position is not a faithful picture of retrieval. Projecting the real embeddings would fix this.
- **KD-tree and cosine.** The KD-tree cannot prune for cosine distance, so it offers no speed-up there.
- **Index build time.** HNSW construction is slow for large collections (see the benchmark), and the graph is rebuilt on every start.
- **Storage.** Data is kept in memory and saved as JSON files after every change. That is fine for hundreds or thousands of chunks, not for millions.
- **No automated tests.** Quality is checked by the benchmark and the small scripts in `word2vec/`.
- **Not a production server.** It has no accounts, rate limits or HTTPS.

Ideas for later: a retrieval test set with expected answers, keyword search alongside vector search, streaming answers, file upload with smarter chunking, and a pretrained sentence-embedding model to compare against the Word2Vec model.
