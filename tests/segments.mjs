import test from "node:test";
import assert from "node:assert/strict";
import {
  candidate,
  defaultVersion,
  segmentRange,
  suggestedEnd,
} from "../web/segments.js";

const song = { seconds: 12.345 };
const lines = [
  { start: 0.7, end: 3 },
  { start: 3, end: 6 },
  { start: 8, end: 11 },
];

test("switch between manual and preset boundaries without moving the hand-off", () => {
  const start = 226812 / 44100;
  const free = segmentRange(song, lines, start);
  assert.equal(free.manual, true);
  assert.equal(free.start, start);
  assert.equal(free.end, song.seconds);
  const stop = suggestedEnd(start, song, lines);
  assert.equal(stop, 6);
  assert.equal(suggestedEnd(5.9, song, lines), 11);
  assert.equal(suggestedEnd(11.1, song, lines), song.seconds);
  const fixed = segmentRange(song, lines, start, stop);
  assert.equal(fixed.manual, false);
  assert.equal(fixed.start, start);
  assert.equal(fixed.first, 1);
  assert.equal(fixed.last, 1);
});

test("arbitrary selections can span pauses and end on the final sample", () => {
  const a = segmentRange(song, lines, 2.09, 9.73);
  assert.equal(a.first, 0);
  assert.equal(a.last, 2);
  assert.equal(segmentRange(song, lines, 3, 8).first, 1);
  assert.equal(segmentRange(song, lines, 3, 8).last, 1);
  assert.ok(segmentRange(song, lines, song.seconds - 0.25, song.seconds));
  for (const [start, end] of [
    [-1, 1],
    [4, 4.249],
    [3, 2],
    [12.1, null],
    [11, 13],
    [NaN, 5],
    [2, Infinity],
  ])
    assert.equal(segmentRange(song, lines, start, end), null);
});

test("reopening the song skips both abandoned previews and unconfirmed microphones", () => {
  const takes = [
    { id: "preview", key: 0, segment: { status: "preview" } },
    { id: "draft", key: 0, segment: { status: "raw" } },
    { id: "other-key", key: 1 },
    { id: "approved", key: 0, segment: { status: "accepted" } },
    { id: "legacy", key: 0 },
  ];
  assert.equal(defaultVersion(takes), "approved");
  assert.equal(defaultVersion(takes.slice(0, 3)), undefined);
  assert.equal(defaultVersion(takes.slice(-1)), "legacy");
  assert.equal(candidate(takes[0]), takes[0].segment);
  assert.equal(candidate(takes[1]), takes[1].segment);
  assert.equal(candidate(takes[3]), null);
  assert.equal(candidate(null), null);
});
