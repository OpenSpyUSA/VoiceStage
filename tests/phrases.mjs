import assert from "node:assert/strict";
import test from "node:test";
import { phraseAdvice, suggestedEdits } from "../web/roll.js";
const f = (n) => 440 * 2 ** ((n - 69) / 12);
function fixture(steps, key = 0) {
  const song = { hz: [], lines: [] };
  const score = { hz: [], lines: [], matched: true, shift: 3.4 };
  for (let i = 0; i < steps.length; i++) {
    song.lines.push({ start: i * 3, end: i * 3 + 3 });
    score.lines.push({ lag: 0, status: "ok" });
    for (let j = 0; j < 300; j++) {
      const note = 56 + Math.floor(j / 65) * 2;
      const active = j >= 25 && j < 275;
      song.hz.push(active ? f(note) : 0);
      const amt = typeof steps[i] === "function" ? steps[i](j) : steps[i];
      score.hz.push(active ? f(note + key + amt + 0.13 * Math.sin(j / 3)) : 0);
    }
  }
  return { song, score, read: () => phraseAdvice(song, score, key) };
}
test("Each correction is absolute and only compensates the residual from the selected backing key", () => {
  for (const key of [-3, 0, 2]) {
    const { read } = fixture([2.3, -1.5, 0.07], key);
    const results = read();
    assert.deepEqual(
      results.map((v) => v.shift),
      [-2.3, 1.5, null],
    );
    assert.deepEqual(read(), results);
  }
});
test("Do not force an octave, mixed deviations, a missing take, or a large leap", () => {
  const { read, score } = fixture([12, (j) => (j < 150 ? 2 : -2), 2, -6]);
  score.lines[2].status = "empty";
  assert.ok(read().every((r) => r.shift === null));
});
test("Skip a sustained syllable across the line cut and uncertain alignment", () => {
  const { read, score } = fixture([2, 2, 2]);
  score.hz.fill(245, 286, 313);
  assert.deepEqual(
    read().map((r) => r.shift),
    [null, null, -2],
  );
  score.matched = false;
  assert.ok(read().every((r) => r.shift === null));
});

test("Large moves are symmetric, relative to the backing, and bounded", () => {
  for (const key of [-2, 0, 3]) {
    const { read } = fixture([4.3, -4.1, 5.5, -6, 12], key);
    assert.deepEqual(
      read().map((r) => r.shift),
      [-4, 4, null, null, null],
    );
  }
});

test("Resolve a timing disagreement only with a close, reliable neighbour", () => {
  const { score, song, read } = fixture([4.3, 4.2, -4.1]);
  score.lines[1].lag = 0.31;
  assert.deepEqual(
    read().map((r) => r.shift),
    [-4, -4, 4],
  );
  score.lines[0].lag = -0.32;
  assert.deepEqual(
    read().map((r) => r.shift),
    [null, null, 4],
  );
  score.lines[0].lag = 0;
  song.lines[0].end = 2.4;
  assert.equal(read()[1].shift, null);
});

test("Do not let a sustained middle hide a conflicting start or end", () => {
  const { read } = fixture([
    (j) => (j < 90 ? -1 : 4),
    (j) => (j > 210 ? 0.5 : 4.2),
    (j) => (j < 145 ? 5 : 2),
  ]);
  assert.ok(read().every((r) => r.shift === null));
});

test("A continuous held note can move together across touching phrases only", () => {
  const { score, song, read } = fixture([4.1, 3.9]);
  score.hz.fill(f(64), 275, 325);
  const both = read();
  assert.deepEqual(
    both.map((r) => [r.shift, r.pair]),
    [
      [-4, 1],
      [-4, 0],
    ],
  );
  assert.deepEqual(suggestedEdits(both, [0, 0]), [
    { i: 0, shift: -4 },
    { i: 1, shift: -4 },
  ]);
  assert.deepEqual(suggestedEdits(both, [-1, 0]), []);
  assert.deepEqual(suggestedEdits(both, [0, -4]), [{ i: 0, shift: -4 }]);
  song.lines[0].end = 2.9;
  assert.ok(read().every((r) => r.shift === null));
  song.lines[0].end = 3;
  score.lines[1].status = "empty";
  assert.ok(read().every((r) => r.shift === null));
});

test("Never split a continuous note when the two corrections disagree", () => {
  const { score, read } = fixture([4, -4]);
  score.hz.fill(f(62), 275, 325);
  assert.ok(read().every((r) => r.shift === null));
});
