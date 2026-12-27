import assert from "node:assert/strict";
import test from "node:test";
import {
  customRange,
  cutTime,
  fitCut,
  parseCutTime,
  horizontalScroll,
  panPitch,
} from "../web/roll.js";
import { previewPatch } from "../web/audio.js";

const song = {
  seconds: 12.344,
  lines: [
    { start: 0.2, end: 3 },
    { start: 3.5, end: 7 },
    { start: 7, end: 11.4 },
  ],
};

test("pitch panning consumes horizontal deltas only, preserving page scroll and pinch zoom", () => {
  const delta = (opts) =>
    horizontalScroll({ deltaX: 0, deltaY: 0, deltaMode: 0, ...opts }, 600);
  assert.equal(delta({ deltaX: 10.5, deltaY: 1 }), 10.5);
  assert.equal(delta({ deltaX: 1, deltaY: -20 }), 0);
  assert.equal(delta({ deltaX: 12, ctrlKey: true }), 0);
  assert.equal(delta({ deltaX: 12, metaKey: true }), 0);
  assert.equal(delta({ deltaY: -3, shiftKey: true, deltaMode: 1 }), -48);
  assert.equal(delta({ deltaX: 1, deltaMode: 2 }), 600);
});

test("pan accumulates before repaint, reverses exactly and clamps at song edges", () => {
  const chart = Object.freeze({ left: 12, duration: 8, scale: 100 });
  const move = (view, px) => panPitch(chart, view, px, 40);
  const right = move(null, 150);
  assert.equal(right.left, 13.5);
  assert.equal(move(right, 50).left, 14);
  assert.equal(move(right, -150).left, chart.left);
  assert.equal(move(right, 1e5).left, 32);
  assert.equal(move(right, -1e5).left, 0);
  assert.equal(move(right, 50).duration, 8);
  const intro = { ...chart, left: -2 };
  const ahead = panPitch(intro, null, 60, 40);
  assert.equal(ahead.left, -1.4);
  assert.equal(panPitch(intro, ahead, -1e5, 40).left, -2);
});

test("mid-line and cross-line punches keep their own times, even at a touching boundary", () => {
  assert.deepEqual(customRange(song, 0.32, 0.57), {
    first: 0,
    last: 0,
    start: 0.32,
    end: 0.57,
    custom: true,
  });
  assert.deepEqual(customRange(song, 2.24, 6.95), {
    first: 0,
    last: 1,
    start: 2.24,
    end: 6.95,
    custom: true,
  });
  assert.equal(customRange(song, 5.2, 7).last, 1);
  assert.equal(customRange(song, 7, 7.26).first, 2);
  assert.equal(customRange(song, 11.9, 12.34).end, 12.34);
  for (const [a, b] of [
    [-1, 1],
    [0.32, 0.56],
    [1, 0],
    [NaN, 1],
    [10, 12.35],
    [0, Infinity],
  ]) {
    assert.equal(customRange(song, a, b), null);
  }
});

test("cut timestamps support minutes, seconds and round trips across a minute", () => {
  for (const value of ["01:09.32", "1：09.32", "69.32", "69,32"])
    assert.equal(parseCutTime(value), 69.32);
  for (const value of ["", "-1", "0:60", "3:2.123", "12abc"])
    assert.ok(Number.isNaN(parseCutTime(value)));
  assert.equal(cutTime(59.999), "01:00.00");
  for (const n of [0, 50, 5999, 6000, 20316])
    assert.equal(Math.round(100 * parseCutTime(cutTime(n / 100))), n);
});

test("framing includes both handles near song edges and across many lines", () => {
  for (const [start, end] of [
    [0, 0.32],
    [0.2, 12],
    [11.75, 12.34],
    [4.12, 5.7],
  ]) {
    const { left, duration } = fitCut(song, customRange(song, start, end));
    assert.ok(left >= 0 && left <= start);
    assert.ok(left + duration >= end && left + duration <= song.seconds + 1e-8);
  }
});

test("draft joins include one second of surrounding vocals without writing to either take", () => {
  const rate = 44100;
  const old = new Float32Array(5 * rate).fill(0.125),
    draft = new Float32Array(rate).fill(0.5);
  const { samples, offset } = previewPatch(old, draft, 2, rate);
  assert.equal(offset, 1);
  assert.equal(samples.length, 3 * rate);
  assert.ok(samples.slice(0, rate + 1).every((x) => x === 0.125));
  assert.ok(samples.slice(2 * rate - 1).every((x) => x === 0.125));
  assert.ok(samples.slice(rate + 662, 2 * rate - 662).every((x) => x === 0.5));
  assert.equal(samples[rate + 330], samples[2 * rate - 331]);
  assert.ok(samples[rate + 330] > 0.125 && samples[rate + 330] < 0.5);
  assert.equal(previewPatch(old, draft, 0, rate).samples[0], 0.5);
  assert.equal(previewPatch(old, draft, 4, rate).samples.at(-1), 0.5);
  assert.ok(old.every((x) => x === 0.125) && draft.every((x) => x === 0.5));
});
