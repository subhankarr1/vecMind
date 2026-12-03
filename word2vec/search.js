const fs = require("fs");
const path = require("path");
const { embed } = require("./embed");
const { cosineSimilarity } = require("./similarity");

// the document chunks saved by your server (word2vec and vectordb are sibling folders)
const DOCS_FILE = process.env.DOCS_FILE ||
    path.join(__dirname, "..", "vectordb", "data", "docs.json");

if (!fs.existsSync(DOCS_FILE)) {
    console.log("Cannot find", DOCS_FILE);
    console.log("Add a document in the app first, or set DOCS_FILE to the right path.");
    process.exit(1);
}

const saved = JSON.parse(fs.readFileSync(DOCS_FILE, "utf8"));
const documents = saved.items || [];

if (!documents.length) {
    console.log("docs.json has no documents yet. Add one in the app first.");
    process.exit(1);
}

const query = process.argv.slice(2).join(" ");
if (!query) {
    console.log('Usage: node search.js "your question"');
    process.exit(1);
}

let queryVector;
try {
    queryVector = embed(query);
} catch {
    console.log("None of the words in the query are known to the model.");
    process.exit(1);
}

const results = [];
let skipped = 0;
for (const doc of documents) {
    try {
        results.push({
            id: doc.id,
            title: doc.title,
            text: doc.text,
            score: cosineSimilarity(queryVector, embed(doc.text)),
        });
    } catch {
        skipped++;   // no known words in this chunk
    }
}

results.sort((a, b) => b.score - a.score);

console.log(`Query: "${query}"`);
console.log(`Searched ${results.length} chunk(s)${skipped ? `, skipped ${skipped} with no known words` : ""}\n`);
results.slice(0, 3).forEach((r, i) => {
    const preview = r.text.length > 90 ? r.text.slice(0, 90) + "…" : r.text;
    console.log(`${i + 1}. [${r.score.toFixed(4)}] ${r.title} (id ${r.id})`);
    console.log(`   ${preview}`);
});