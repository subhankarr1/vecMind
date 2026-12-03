const { embed } = require("./embed");
const { cosineSimilarity } = require("./similarity");

const pairs = [
  ["the king is dead", "the prince is dead"],
  ["the king is dead", "bring me bread and wine"],
];

for (const [a, b] of pairs) {
  const score = cosineSimilarity(embed(a), embed(b));
  console.log(score.toFixed(4), "|", a, "<->", b);
}