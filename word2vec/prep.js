const fs = require('fs');

// read the text and split it into lowercase words
const text = fs.readFileSync('corpus.txt', 'utf8').toLowerCase();
const words = text.match(/[a-z']+/g) || [];
console.log('total words:', words.length);

// count how often each word appears
const counts = new Map();
for (const w of words) counts.set(w, (counts.get(w) || 0) + 1);

// keep only words that appear at least 3 times, and give each one a number
const wordToId = new Map();
const idToWord = [];
for (const [w, c] of counts) {
  if (c >= 3) { wordToId.set(w, idToWord.length); idToWord.push(w); }
}
console.log('unique words kept:', idToWord.length);

// turn the whole text into a list of numbers
const data = words.filter(w => wordToId.has(w)).map(w => wordToId.get(w));
console.log('first 10 words:', data.slice(0, 10).map(i => idToWord[i]).join(' '));