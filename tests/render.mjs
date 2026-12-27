import * as segments from "../web/segments.js";
import { fitCut } from "../web/roll.js";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { setImmediate as flush } from "node:timers/promises";
import { runInNewContext } from "node:vm";

// Run the browser's take and job handlers with a fake clock and local API.
// No server, microphone, DOM package or recording files are required.
const app = readFileSync(new URL("../web/app.js", import.meta.url), "utf8")
  .replace(/^import [^;]+;/gm, "")
  .replace(/^init\(\);$/m, "");
const capture = {
  id: "a",
  raw: "a",
  key: 0,
  edits: [{ i: 0, shift: 1 }],
  spans: [[1, 2]],
};
const voice = { ...capture, id: "b", parent: "a", preset: "svc_live" };
const score = { lines: [{ status: "ok" }] };
const job = { id: "job", song: "song", state: "working", progress: 0 };
const ready = { ...job, state: "ready", result: "b" };
const allModels = {
  presets: ["svc_live", "svc_stage", "svc_mine", "svc_base"],
  message: "",
};
function studio(responses, config = allModels) {
  const paths = [],
    progress = [],
    toasts = [];
  const fields = {
    preset: {
      replaceChildren(...groups) {
        this.groups = groups;
      },
    },
    wave: { setAttribute() {} },
    status: {},
    modelStatus: {},
    cancelJob: { scrollIntoView() {} },
    key: { firstElementChild: {}, lastElementChild: {} },
    record: { classList: { toggle() {} } },
    play: { firstElementChild: {}, setAttribute() {} },
    generate: { lastElementChild: {} },
    punchReview: { showModal() {} },
    parts: { dataset: {}, replaceChildren() {} },
  };
  let now = 0;
  const handlers = runInNewContext(
    `${app}
    engine = { clear() {}, async buffer() {} };
    s.song = { id: "song", takes: [] };
    api = request;
    toast = message;
    listing = takeMenu = paint = selectLine = editor = () => {};
    rebuildPractice = () => { s.practice = [{start: 1, end: 2}] };
    const refreshControls = controls;
    refreshRange = () => {};
    controls = syncPreset;
    modelMenu(config);
    bindSegments();
    ({s, engine, levels, record, play, openTake, saveTake, cancelJob, poll, loadSong, modelStatus,
      showSegment, restoreBase, generate, reviewPunch, refreshControls, init})`,
    {
      ...segments,
      fitCut,
      config,
      cutTime: String,
      Option: class {
        constructor(text, value) {
          Object.assign(this, { text, value });
        }
      },
      document: {
        querySelectorAll: () => [],
        getElementById: (id) => (fields[id] ??= {}),
        createElement: () => ({
          replaceChildren(...options) {
            this.options = options;
          },
        }),
      },
      sessionStorage: {
        getItem(key) {
          if (key === "access") return "test";
        },
        setItem() {},
      },
      peaks: () => [],
      time: String,
      history: { replaceState() {} },
      location: { hash: "", reload: () => paths.push("reload") },
      phraseAdvice: () => [],
      performance: { now: () => now },
      message: (text) => toasts.push(text),
      setTimeout(callback, delay) {
        progress.push([fields.status.textContent, delay]);
        now += delay;
        queueMicrotask(callback);
      },
      async request(path, body) {
        paths.push(path);
        assert.ok(path in responses, "Unexpected request " + path);
        const response = responses[path];
        return typeof response === "function" ? response(body) : response;
      },
    },
  );
  return { ...handlers, paths, progress, toasts, fields };
}

test("a vocal-only song guides practice and recording while keeping personal audio isolated", async () => {
  const song = {
    id: "solo",
    backingMethod: "vocal_only",
    takes: [],
    hz: [220],
    seconds: 3,
  };
  const normal = { id: "band", takes: [], hz: [330], seconds: 3 };
  const ui = studio({ "/api/song/solo": song, "/api/song/band": normal });
  const sliders = {
    guide: "-18",
    music: "-3",
    voice: "1",
    reverb: "5",
    offset: "20",
  };
  for (const [id, value] of Object.entries(sliders)) {
    ui.fields[id] = { id, value, nextElementSibling: {} };
  }
  ui.fields.match = { checked: true };
  ui.fields.backingInfo = { classList: { toggle() {} } };
  const waves = [],
    started = [];
  ui.engine.buffer = async (path) => waves.push(path);
  ui.engine.start = async (opts) => started.push(opts);
  ui.engine.ctx = { sampleRate: 44100 };
  ui.s.busy = false;
  await ui.loadSong("solo");
  assert.deepEqual(waves, ["/api/track/solo/vocal/0"]);
  assert.match(ui.fields.backingInfo.textContent, /暂无伴奏/);
  assert.equal(ui.fields.originalSource.textContent, "现场人声");
  assert.equal(ui.fields.backingSource.textContent, "跟练");
  assert.equal(ui.fields.musicFader.hidden, true);
  assert.equal(ui.fields.exportLabel.textContent, "导出清唱");
  await ui.play();
  assert.equal(started[0].kind, "backing");
  assert.equal(started[0].levels.guide, -6);
  assert.equal(started[0].levels.music, -60);
  ui.record("here");
  await flush();
  assert.equal(started[1].record, true);
  assert.equal(started[1].levels.guide, -6);
  ui.s.record = null;
  ui.s.practice = [{ start: 35, end: 38 }, { start: 222, end: 229 }];
  ui.s.song.seconds = 247;
  ui.record("all");
  await flush();
  assert.equal(started[2].start, 33.65);
  assert.equal(started[2].end, 230.5);
  ui.s.record = null;
  ui.s.take = { ...voice, edits: [] };
  for (const kind of ["raw", "voice"]) {
    await ui.play(kind);
    assert.equal(started.at(-1).levels.guide, -60);
    assert.equal(started.at(-1).levels.music, -60);
  }
  assert.equal(ui.levels().guide, -60);
  assert.equal(ui.levels().music, -60);
  ui.fields.guide.value = "-60";
  assert.equal(ui.levels("backing").guide, -60);
  ui.fields.voice.value = "3";
  ui.fields.match.checked = false;
  await ui.loadSong("band");
  assert.equal(waves.at(-1), "/api/track/band/backing/0");
  assert.equal(ui.fields.musicFader.hidden, false);
  assert.equal(ui.fields.originalSource.textContent, "原曲");
  assert.equal(ui.fields.backingSource.textContent, "伴奏");
  assert.equal(ui.fields.exportLabel.textContent, "导出翻唱");
  assert.equal(ui.fields.match.checked, true);
  for (const [id, value] of Object.entries(sliders))
    assert.equal(ui.fields[id].value, value);
});

test("a song opens on the saved voice but defaults new renders to 现场力度", async () => {
  let sent;
  const ui = studio({
    "/api/song/song": { id: "song", takes: [voice], hz: [220] },
    "/api/take/song/b/score": score,
    "/api/render": (body) => {
      sent = body;
      return { ...job, state: "cancelled" };
    },
  });
  await ui.loadSong("song");
  const { preset } = ui.fields;
  const names = preset.groups.flatMap((group) => group.options);
  assert.match(preset.groups[0].label, /同句引导/);
  assert.equal(names[0].value, "svc_stage");
  assert.equal(names[0].text, "现场力度");
  assert.equal(names[1].value, "svc_mine");
  assert.equal(names[1].text, "我的力度");
  assert.equal(names.find((o) => o.value === "svc_live").text, "现场 0.6");
  assert.equal(names.find((o) => o.value === "svc_base").text, "基础模型");
  assert.equal(names.length, 4);
  assert.equal(ui.s.source, "voice");
  assert.equal(ui.s.take.preset, "svc_live");
  assert.equal(preset.value, "svc_stage");
  assert.match(ui.modelStatus(), /重做/);
  await ui.generate();
  assert.equal(sent.id, voice.id);
  assert.equal(sent.preset, "svc_stage");
  assert.equal(ui.s.take.preset, "svc_live");
});

test("startup loads available models and offers a refresh for an empty library", async () => {
  const ui = studio({
    "/api/songs": [],
    "/api/models": { presets: ["svc_base"], message: "" },
  });
  await ui.init();
  assert.deepEqual(ui.paths, ["/api/songs", "/api/models"]);
  assert.equal(ui.fields.preset.value, "svc_base");
  assert.equal(ui.fields.firstRun.hidden, false);
  assert.equal(ui.fields.locked.hidden, true);
  ui.fields.reloadSongs.onclick();
  assert.equal(ui.paths.at(-1), "reload");
});

test("missing engine status stays visible when the library is also empty", async () => {
  const ui = studio({
    "/api/songs": [],
    "/api/models": { presets: [], message: "尚未安装变声引擎" },
  });
  await ui.init();
  assert.equal(ui.fields.firstRun.hidden, false);
  assert.equal(ui.fields.setupNotice.hidden, false);
  assert.equal(ui.fields.setupNotice.textContent, "尚未安装变声引擎");
});

test("only available presets appear, with a stable default when changing songs", async () => {
  for (const [presets, expected] of [
    [["svc_base", "svc_live", "svc_mine"], "svc_live"],
    [["svc_mine", "svc_base"], "svc_base"],
    [["svc_mine"], "svc_mine"],
    [["svc_stage", "svc_base"], "svc_stage"],
  ]) {
    const ui = studio(
      { "/api/song/next": { id: "next", takes: [], hz: [330] } },
      { presets: [...presets, "unknown"], message: "部分模型未安装" },
    );
    const { preset, modelNotice } = ui.fields;
    const names = preset.groups.flatMap((g) => g.options.map((o) => o.value));
    assert.deepEqual(names.sort(), presets.slice().sort());
    assert.equal(preset.value, expected);
    assert.equal(modelNotice.hidden, false);
    assert.equal(modelNotice.textContent, "部分模型未安装");
    preset.value = presets.at(-1);
    preset.onchange();
    await ui.loadSong("next");
    assert.equal(preset.value, expected);
  }
});

test("missing models leave raw recording, punch-in, editing and export usable", async () => {
  const ui = studio(
    { "/api/capture": capture, "/api/take/song/a/score": score },
    { presets: [], message: "缺少本机模型文件" },
  );
  ui.s.busy = false;
  ui.s.practice = [{ start: 1, end: 2, label: "第 1 句" }];
  ui.engine.ctx = { sampleRate: 44100 };
  await ui.saveTake({ start: 1 }, {});
  ui.refreshControls();
  const f = ui.fields;
  assert.equal(f.modelNotice.textContent, "缺少本机模型文件");
  assert.equal(f.modelNotice.hidden, false);
  assert.equal(f.preset.disabled, true);
  assert.equal(f.generate.disabled, true);
  assert.equal(f.startSegments.disabled, true);
  assert.equal(f.record.disabled, false);
  assert.equal(f.gain.disabled, false);
  assert.equal(f.export.disabled, false);
  assert.equal(ui.s.source, "raw");
  ui.reviewPunch(
    { first: 0, last: 0, preset: f.preset.value },
    { start: 1, end: 2 },
    { size: 88244 },
  );
  assert.equal(f.renderPunch.disabled, true);
  assert.equal(f.keepPunch.textContent, "保存原声");
  assert.doesNotMatch(f.punchHint.textContent, /undefined/);
  await ui.generate("svc_live");
  assert.deepEqual(ui.paths, ["/api/capture", "/api/take/song/a/score"]);
});

test("a segment never silently switches to a different installed model", async () => {
  const part = {
    ...capture,
    basis: voice.id,
    segment: { start: 1, end: 2, status: "raw" },
  };
  const ui = studio(
    { "/api/take/song/a/score": score },
    { presets: ["svc_base"], message: "" },
  );
  ui.s.song.takes = [part, voice];
  ui.s.song.seconds = 3;
  ui.s.practice = [{ start: 1, end: 2 }];
  ui.s.busy = false;
  await ui.openTake("a");
  ui.refreshControls();
  assert.equal(ui.fields.generate.disabled, true);
  assert.equal(ui.fields.retrySegment.disabled, true);
  assert.equal(ui.fields.advanceSegment.disabled, true);
  assert.match(ui.modelStatus(), /不可用/);
  await ui.generate();
  assert.deepEqual(ui.paths, ["/api/take/song/a/score"]);
});

test("the two guided presets distinguish the source of the dynamics", () => {
  const ui = studio({});
  const { preset } = ui.fields;
  assert.equal(preset.value, "svc_stage");
  assert.match(ui.modelStatus(), /原唱.*不自动移调/);
  preset.value = "svc_mine";
  preset.onchange();
  assert.match(ui.modelStatus(), /你的力度/);
});

test("an older 我的力度 take still plays and continues as 我的力度", async () => {
  const ui = studio({ "/api/take/song/b/score": score });
  ui.s.song.takes = [{ ...voice, preset: "svc_mine" }];
  ui.s.practice = [{ start: 1, end: 2 }];
  ui.s.busy = false;
  await ui.openTake("b");
  const { preset } = ui.fields;
  assert.equal(ui.s.take.preset, "svc_mine");
  assert.equal(ui.s.source, "voice");
  assert.equal(preset.value, "svc_stage");
  ui.showSegment({ start: 1, end: 2, first: 0, manual: true });
  assert.equal(preset.value, "svc_mine");
  await ui.restoreBase(false);
  assert.equal(preset.value, "svc_stage");
});

test("segment continuation inherits the old model without changing the next render", async () => {
  const ui = studio({ "/api/take/song/b/score": score });
  ui.s.song.takes = [voice];
  ui.s.practice = [{ start: 1, end: 2 }];
  ui.s.busy = false;
  await ui.openTake("b");
  const { preset } = ui.fields;
  assert.equal(preset.value, "svc_stage");
  ui.showSegment({ start: 1, end: 2, first: 0, manual: true });
  assert.equal(preset.value, "svc_live");
  await ui.restoreBase(false);
  assert.equal(preset.value, "svc_stage");
  preset.value = "svc_base";
  preset.onchange();
  await ui.openTake("b");
  assert.equal(preset.value, "svc_base");
  ui.showSegment({ start: 1, end: 2, first: 0, manual: true });
  assert.equal(preset.value, "svc_live");
  await ui.openTake(null);
  assert.equal(preset.value, "svc_base");
});

test("a manual model survives microphone saves and resets when changing songs", async () => {
  const ui = studio({
    "/api/capture": capture,
    "/api/take/song/a/score": score,
    "/api/song/next": { id: "next", takes: [], hz: [330] },
  });
  const { preset } = ui.fields;
  preset.value = "svc_live";
  preset.onchange();
  await ui.saveTake({ start: 1 }, {});
  assert.equal(preset.value, "svc_live");
  await ui.loadSong("next");
  assert.equal(preset.value, "svc_stage");
});

test("reopening a pending segment pins its basis for generation only", async () => {
  const part = {
    ...capture,
    id: "c",
    raw: "c",
    basis: voice.id,
    segment: { start: 1, end: 2, status: "raw" },
  };
  const ui = studio({
    "/api/take/song/c/score": score,
    "/api/take/song/a/score": score,
    "/api/render": (body) => {
      assert.equal(body.preset, "svc_live");
      return { ...job, state: "cancelled" };
    },
  });
  ui.s.song.takes = [part, voice, capture];
  ui.s.song.seconds = 3;
  ui.s.practice = [{ start: 1, end: 2 }];
  await ui.openTake("c");
  assert.equal(ui.fields.preset.value, "svc_live");
  await ui.generate();
  assert.equal(ui.fields.preset.value, "svc_live");
  await ui.openTake("a");
  assert.equal(ui.fields.preset.value, "svc_stage");
});

test("a long 我的力度 job keeps polling and reopens its voice after completion", async () => {
  const mine = { ...voice, preset: "svc_mine" };
  let polls = 0;
  const ui = studio({
    "/api/capture": capture,
    "/api/take/song/a/score": score,
    "/api/render": (body) => {
      assert.equal(body.preset, "svc_mine");
      return job;
    },
    "/api/job": () => (++polls < 1000 ? job : ready),
    "/api/take/song/b/info": mine,
  });
  ui.fields.preset.value = "svc_mine";
  ui.fields.preset.onchange();
  await ui.saveTake({ start: 1 }, {}, ui.fields.preset.value);
  assert.equal(polls, 1000);
  assert.equal(ui.s.take.preset, "svc_mine");
  assert.equal(ui.s.source, "voice");
  assert.equal(ui.s.job, null);
});

test("a punch can finish rendering before its one shared score request", async () => {
  const wait = Promise.withResolvers();
  const ui = studio({
    "/api/capture": capture,
    "/api/take/song/a/score": wait.promise,
    "/api/render": (body) => {
      assert.equal(body.id, "a");
      assert.equal(body.preset, "svc_live");
      assert.equal(body.edits[0].shift, 1);
      return job;
    },
    "/api/job": ready,
    "/api/take/song/b/info": voice,
  });
  const saving = ui.saveTake({ start: 1 }, {}, "svc_live");
  await flush();
  assert.equal(ui.s.source, "voice");
  assert.equal(ui.s.score, null);
  assert.equal(ui.s.pos, 1);
  wait.resolve(score);
  await saving;
  await flush();
  assert.equal(ui.s.score, score);
  await ui.openTake("a");
  assert.equal(ui.s.source, "raw");
  assert.equal(ui.s.score, score);
  assert.deepEqual(ui.paths, [
    "/api/capture",
    "/api/take/song/a/score",
    "/api/render",
    "/api/job",
    "/api/take/song/b/info",
  ]);
});

test("cancelling keeps the saved punch, and a stale score cannot replace a new song's score", async () => {
  const wait = Promise.withResolvers(),
    stopped = Promise.withResolvers();
  const next = { lines: [{ status: "review" }] };
  const ui = studio({
    "/api/capture": capture,
    "/api/take/song/a/score": wait.promise,
    "/api/render": job,
    "/api/job": stopped.promise,
    "/api/cancel": ({ id }) => stopped.resolve({ id, state: "cancelled" }),
    "/api/take/next/a/score": next,
  });
  const saving = ui.saveTake({ start: 1 }, {}, "svc_live");
  await flush();
  await ui.cancelJob();
  await saving;
  assert.equal(ui.s.take, capture);
  assert.equal(ui.s.source, "raw");
  assert.equal(ui.s.job, null);
  ui.s.song = { id: "next", takes: [capture] };
  await ui.openTake("a");
  wait.resolve(score);
  await flush();
  assert.equal(ui.s.score, next);
});

test("score failure does not block a render or repeat the error on a derived take", async () => {
  let attempts = 0;
  const ui = studio({
    "/api/capture": capture,
    "/api/take/song/a/score": () => {
      if (!attempts++) throw Error("no pitch");
      return score;
    },
    "/api/render": job,
    "/api/job": ready,
    "/api/take/song/b/info": voice,
  });
  await ui.saveTake({ start: 1 }, {}, "svc_live");
  assert.equal(ui.s.source, "voice");
  assert.equal(ui.s.score, null);
  assert.equal(ui.toasts.filter((t) => t.includes("无法分析")).length, 1);
  await ui.openTake("a");
  assert.equal(ui.s.score, score);
});

test("report phases and elapsed time, polling faster at the end without premature 100%", async () => {
  const queue = [0.03, 0.12, 0.95, 1].map((progress) => ({ ...job, progress }));
  const ui = studio({
    "/api/job": () => queue.shift() ?? { ...job, state: "cancelled" },
  });
  await ui.poll(job, 0);
  assert.deepEqual(
    ui.progress.map(([text]) => text.split(" · ")[0]),
    [
      "定位人声 0%",
      "准备模型 3%",
      "分段变声 12%",
      "合并保存 95%",
      "合并保存 99%",
    ],
  );
  assert.match(ui.progress.at(-1)[0], /已用 1 秒/);
  assert.ok(ui.progress.at(-1)[1] < ui.progress[2][1]);
});

test("delayed version info cannot replace the active take or its comparison parent", async () => {
  const info = Promise.withResolvers();
  const adjusted = { ...voice, id: "c", parent: "b", edits: [] };
  const ui = studio({
    "/api/take/song/a/info": info.promise,
    "/api/take/song/b/score": score,
  });
  ui.s.song.takes = [adjusted, voice, { id: "a" }];
  const old = ui.openTake("a");
  await ui.openTake("b");
  await ui.openTake("c");
  info.resolve(capture);
  await old;
  assert.equal(ui.s.take, adjusted);
  assert.equal(ui.s.before, voice);
  assert.equal(ui.s.score, score);
  assert.deepEqual(ui.paths, [
    "/api/take/song/a/info",
    "/api/take/song/b/score",
  ]);
});
