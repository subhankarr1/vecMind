
import { embed } from "./embed.js";
import { cosineSimilarity } from "./similarity.js";

const s1 = "The king rules the kingdom";
const s2 = "The prince governs the country";
const s3 = "I like eating pizza";

const v1 = embed(s1);
const v2 = embed(s2);
const v3 = embed(s3);

console.log("Sentence 1 vs Sentence 2:",
    cosineSimilarity(v1, v2));

console.log("Sentence 1 vs Sentence 3:",
    cosineSimilarity(v1, v3));
