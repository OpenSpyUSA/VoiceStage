import assert from "node:assert/strict";
import test from "node:test";
import { practiceRows, lyricPair, customRange } from "../web/roll.js";

test("a split through a sustained lyric stays on the previous row until the next cue", () => {
  const song = {
    seconds: 12,
    lines: [
      { start: 1, end: 4 },
      { start: 4, end: 9, refNote: "A3" },
      { start: 9.2, end: 12 },
    ],
    lyrics: [
      [1.1, "第一行"],
      [3, "上一句"],
      [5.59, "目标句"],
      [9.3, "下一句"],
    ],
    hz: Array(1200).fill(0).fill(220, 310, 531).fill(294, 568, 840),
  };
  const original = structuredClone(song);
  const rows = practiceRows(song);
  assert.deepEqual(song, original);
  assert.equal(rows[0].label, "第一行 上一句");
  assert.equal(rows[0].end, 5.59);
  assert.deepEqual(lyricPair(rows[0], song.lyrics, 5.58), ["上一句", "目标句"]);
  assert.equal(rows[1].refNote, "D4");
  assert.equal(rows[1].start, 5.59);
  assert.deepEqual(lyricPair(rows[1], song.lyrics, 5.59), ["目标句", "下一句"]);
  assert.deepEqual(customRange(song, 5, 5.59, rows), {
    first: 0,
    last: 0,
    start: 5,
    end: 5.59,
    custom: true,
  });
  assert.equal(customRange(song, 5.59, 9, rows).first, 1);
});
test("voiced onset has a short lead-in, and a revised lyric time replaces the old boundary", () => {
  const song = {
    lines: [
      { start: 0, end: 2 },
      { start: 2, end: 6 },
    ],
    lyrics: [
      [0, "前"],
      [4.1, "后"],
    ],
    hz: Array(600).fill(440),
  };
  const [, row] = practiceRows(song);
  assert.equal(row.start, 4);
  assert.equal(lyricPair(row, song.lyrics, row.start)[0], "后");
  song.lyrics[1][0] = 2.2;
  const [, updated] = practiceRows(song);
  assert.equal(updated.start, 2);
  assert.equal(lyricPair(updated, song.lyrics, 2)[0], "后");
});
test("cues just before a boundary or in a breath are assigned once to the next entrance", () => {
  const song = {
    lines: [
      { start: 0, end: 2 },
      { start: 2, end: 5 },
      { start: 6, end: 9 },
    ],
    lyrics: [
      [0, "甲"],
      [1.88, "乙"],
      [5.4, "丙"],
    ],
    hz: [],
  };
  const rows = practiceRows(song);
  assert.deepEqual(
    rows.map((r) => r.label),
    ["甲", "乙", "丙"],
  );
  assert.deepEqual(
    rows.map((r) => lyricPair(r, song.lyrics, r.start)[0]),
    ["甲", "乙", "丙"],
  );
});
test("continuations and untimed rows do not borrow a stale lyric", () => {
  const song = {
    lines: [
      { start: 0, end: 2 },
      { start: 2, end: 4 },
      { start: 10, end: 14 },
    ],
    lyrics: [[0, "长音"]],
    hz: [],
  };
  const rows = practiceRows(song);
  assert.equal(rows[1].label, "长音（续）");
  assert.deepEqual(lyricPair(rows[1], song.lyrics, 2), ["长音", ""]);
  assert.deepEqual(lyricPair(rows[2], song.lyrics, 10), ["第 3 句", ""]);
  assert.equal(practiceRows({ ...song, lyrics: [] })[0].label, "第 1 句");
});
