
const fs = require("fs");
const path = require("path");

const model = JSON.parse(
    fs.readFileSync(
        path.join(__dirname, "vectors.json"),
        "utf8"
    )
);

const { words, vectors } = model;

const wordToId = new Map();

words.forEach((word, index) => {
    wordToId.set(word, index);
});

function cosineSimilarity(a, b) {
    let dot = 0;
    let magA = 0;
    let magB = 0;

    for (let i = 0; i < a.length; i++) {
        dot += a[i] * b[i];
        magA += a[i] * a[i];
        magB += b[i] * b[i];
    }

    if (magA === 0 || magB === 0) return 0;

    return dot / (Math.sqrt(magA) * Math.sqrt(magB));
}

function nearestWords(word, k = 10) {
    if (!wordToId.has(word)) {
        console.log("Word not found:", word);
        return;
    }

    const target = vectors[wordToId.get(word)];

    const results = words
        .map((w, i) => ({
            word: w,
            score: cosineSimilarity(target, vectors[i])
        }))
        .filter(item => item.word !== word)
        .sort((a, b) => b.score - a.score)
        .slice(0, k);

    console.log(`\nNearest words to "${word}":\n`);

    results.forEach((item, i) => {
        console.log(
            `${i + 1}. ${item.word} (${item.score.toFixed(4)})`
        );
    });
}

const word1 = (process.argv[2] || "").toLowerCase();
const word2 = (process.argv[3] || "").toLowerCase();

if (!word1) {
    console.log("Usage: node evaluate.js <word1> <word2>");
    process.exit(1);
}

nearestWords(word1);

if (word2) {
    if (!wordToId.has(word2)) {
        console.log(`\nWord not found: ${word2}`);
    } else if (wordToId.has(word1)) {
        const score = cosineSimilarity(
            vectors[wordToId.get(word1)],
            vectors[wordToId.get(word2)]
        );

        console.log(
            `\nSimilarity (${word1}, ${word2}): ${score.toFixed(4)}`
        );
    }
}
