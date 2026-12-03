const fs = require("fs");
const path = require("path");

// load the trained word vectors 
const model = JSON.parse(
    fs.readFileSync(path.join(__dirname, "vectors.json"), "utf8")
);

const wordToVector = new Map();
model.words.forEach((word, i) => {
    wordToVector.set(word, model.vectors[i]);
});

const DIM = model.dim;


const STOP = new Set([
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "am",
    "do", "does", "did", "who", "what", "which", "how", "when", "where", "why",
    "in", "on", "at", "to", "of", "and", "or", "for", "with", "by", "from",
    "it", "its", "this", "that", "these", "those",
    "i", "you", "he", "she", "we", "they", "me", "my", "your",
    "his", "her", "our", "their"
]);

function embed(text) {
    const words = text.toLowerCase().match(/[a-z']+/g) || [];

    // drop common words; if that leaves nothing, use all the words
    const content = words.filter(w => !STOP.has(w));
    const used = content.length ? content : words;

    const vectors = used
        .map(word => wordToVector.get(word))
        .filter(Boolean);

    if (vectors.length === 0) {
        throw new Error("No known words found");
    }

    // mean pooling: average all the word vectors
    const result = new Array(DIM).fill(0);
    for (const vector of vectors) {
        for (let i = 0; i < DIM; i++) {
            result[i] += vector[i];
        }
    }
    for (let i = 0; i < DIM; i++) {
        result[i] /= vectors.length;
    }

   
    const magnitude = Math.sqrt(
        result.reduce((sum, x) => sum + x * x, 0)
    );

    if (magnitude === 0) {
        throw new Error("Zero embedding generated");
    }

    return result.map(x => x / magnitude);
}

module.exports = { embed, dim: DIM };