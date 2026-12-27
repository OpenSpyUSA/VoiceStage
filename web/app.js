import {
  segmentRange,
  suggestedEnd,
  candidate,
  defaultVersion,
} from "./segments.js";
import { Engine } from "./audio.js";
import {
  clamp,
  peaks,
  roll,
  timeline,
  time,
  customRange,
  cutTime,
  parseCutTime,
  fitCut,
  horizontalScroll,
  panPitch,
  practiceRows,
  lyricPair,
  phraseAdvice,
  suggestedEdits,
} from "./roll.js";
const $ = (id) => document.getElementById(id);
const paths = {
  cut: "M8.5 7.5 21 20M8.5 16.5 21 4M9 6a3 3 0 1 1-6 0 3 3 0 0 1 6 0Zm0 12a3 3 0 1 1-6 0 3 3 0 0 1 6 0Z",
  lock: "M5 10h14v11H5z M8 10V7a4 4 0 0 1 8 0v3 M12 14v3",
  import: "M4 15v5h16v-5 M12 15V3m-5 5 5-5 5 5",
  save: "M4 16v4h16v-4 M12 3v12m-5-5 5 5 5-5",
  down: "m6 9 6 6 6-6",
  flag: "M5 21V4c5-5 9 4 15 0v10c-6 4-10-5-15 0",
  text: "M3 5h18M3 10h13M3 15h18M3 20h9",
  back: "M5 5v14M19 5 8 12l11 7Z",
  play: "M6 4v16l13-8Z",
  pause: "M6 4h3v16H6z M15 4h3v16h-3z",
  phones:
    "M3 14v-2a9 9 0 0 1 18 0v2M3 14h4v7H5q-2 0-2-2zM21 14h-4v7h2q2 0 2-2z",
  reset: "M4 10a8 8 0 1 1 1 6M4 4v6h6",
  mic: "M9 6a3 3 0 0 1 6 0v6a3 3 0 1 1-6 0zM5 11v1a7 7 0 0 0 14 0v-1M12 19v3",
  ear: "M3 9v6h4l5 4V5L7 9z M16 9a4 4 0 0 1 0 6M19 6a8 8 0 0 1 0 12",
  magic: "M3 11v2M7 6v12M11 3v18M15 9v6M19 5v14M23 10v4",
};
function icon(el, n) {
  el.innerHTML =
    '<svg aria-hidden="true" viewBox="0 0 24 24" fill="' +
    (["play", "pause"].includes(n) ? "currentColor" : "none") +
    '" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="' +
    paths[n] +
    '"/></svg>';
}
document
  .querySelectorAll("[data-icon]")
  .forEach((el) => icon(el, el.dataset.icon));
const guidedModels = {
  svc_stage: "现场力度",
  svc_mine: "我的力度",
};
const localModels = {
  svc_live: "现场 0.6",
  svc_base: "基础模型",
};
const models = { ...guidedModels, ...localModels };
const modelOrder = ["svc_stage", "svc_live", "svc_base", "svc_mine"];
const sign = (x) => (x > 0 ? "+" + x : String(x));
const keyName = (k) => (k ? sign(k) + " 半音" : "原调");
const noteNames = [
  "C",
  "C♯",
  "D",
  "D♯",
  "E",
  "F",
  "F♯",
  "G",
  "G♯",
  "A",
  "A♯",
  "B",
];
const s = {
  pos: 0,
  line: 0,
  key: 0,
  keyLocked: true,
  source: "backing",
  available: new Set(),
  defaultPreset: "",
  renderPreset: "",
  busy: true,
  edits: [],
  record: null,
  segmentMode: false,
  range: null,
  panView: null,
  job: null,
  follow: false,
  filter: false,
  adjustedOnly: false,
  advice: [],
  before: null,
};
let engine,
  token = sessionStorage.getItem("access"),
  timer,
  frame;
const ticket = location.hash.slice(1);
history.replaceState(null, "", "/");
function toast(text) {
  clearTimeout(timer);
  $("toast").textContent = text;
  $("toast").hidden = false;
  timer = setTimeout(() => ($("toast").hidden = true), 5200);
}
function errorText(e) {
  if (e.name === "NotAllowedError")
    return "麦克风未获授权。请在浏览器的网站设置中允许本机录音。";
  if (e.name === "NotFoundError") return "没有找到可用的麦克风。";
  return e.message || "操作未完成，请重试。";
}
async function api(path, body, header = {}, binary = false) {
  const h = { ...header };
  if (token) h.Authorization = "Bearer " + token;
  if (body?.constructor === Object) {
    body = JSON.stringify(body);
    h["Content-Type"] = "application/json";
  }
  const res = await fetch(path, {
    method: body == null ? "GET" : "POST",
    body,
    headers: h,
    credentials: "omit",
    cache: "no-store",
  });
  if (!res.ok) {
    const obj = await res.json().catch(() => ({}));
    throw Error(obj.error || "服务连接中断，请重新打开录音室。");
  }
  return binary ? res : res.json();
}
const audioFetch = async (path) =>
  (await api(path, null, {}, true)).arrayBuffer();
const vocalOnly = () => s.song?.backingMethod === "vocal_only";
const vocalGuideDb = "-6";
const mixSliders = ["voice", "music", "guide", "reverb", "offset"];
let normalMix;
function setBackingMode(wasVocalOnly) {
  const solo = vocalOnly();
  if (solo === wasVocalOnly) return;
  // The guide is a monitor feed. Restore the normal mix on leaving this mode.
  if (solo) {
    normalMix = {
      sliders: Object.fromEntries(mixSliders.map((k) => [k, $(k).value])),
      match: $("match").checked,
    };
    $("guide").value = vocalGuideDb;
    valueLabel($("guide"));
  } else {
    for (const k of mixSliders) {
      $(k).value = normalMix.sliders[k];
      valueLabel($(k));
    }
    $("match").checked = normalMix.match;
  }
  text("backingInfo", solo ? "现场人声 · 暂无伴奏" : "本地伴奏");
  $("backingInfo").classList.toggle("vocalOnly", solo);
  text("originalSource", solo ? "现场人声" : "原曲");
  text("backingSource", solo ? "跟练" : "伴奏");
  $("musicFader").hidden = solo;
  text("exportLabel", solo ? "导出清唱" : "导出翻唱");
  text(
    "mixNote",
    solo
      ? "跟练和录音时可调原唱引导，回放与导出只含你的清唱。"
      : "人声慢了就往左调，导出不含引导声。",
  );
  $("followBox").title = solo
    ? "只移动对比曲线，原唱不变"
    : "只移动对比曲线，伴奏不变";
}
function hint() {
  if (vocalOnly())
    return "暂无伴奏，戴耳机跟原唱练唱。可调低或关闭「原唱引导」。";
  return "建议戴有线耳机，录音只收麦克风。";
}
function status(text = hint()) {
  $("status").textContent = text;
}
const takePath = (id, kind) => "/api/take/" + s.song.id + "/" + id + "/" + kind;
function levels(kind = "", take = s.take) {
  const m = {};
  for (const k of mixSliders) m[k] = Number($(k).value);
  if (vocalOnly()) {
    m.music = -60;
    if (kind !== "backing") m.guide = -60;
  }
  m.match = $("match").checked;
  if (m.match && m.voice > -60 && kind) m.voice += take?.trim?.[kind] || 0;
  m.reverb /= 100;
  return m;
}
const fullEdits = () =>
  s.edits
    .map((e) => ({ ...s.song.lines[e.i], ...e }))
    .sort((a, b) => a.i - b.i);
const shiftKey = (edits) =>
  edits
    .filter((e) => e.shift)
    .map((e) => e.i + ":" + e.shift)
    .sort()
    .join(",");
function pending() {
  return shiftKey(s.edits) !== shiftKey(s.take?.preset ? s.take.edits : []);
}
function controls() {
  const lock = s.busy || !!s.record,
    has = !!s.take;
  document
    .querySelectorAll("[data-lock],#list button,#review,#follow,#issues button")
    .forEach((b) => (b.disabled = lock));
  $("raise").disabled = lock || s.keyLocked || s.key >= 6;
  $("lower").disabled = lock || s.keyLocked || s.key <= -6;
  $("key").firstElementChild.hidden = !s.keyLocked;
  $("key").lastElementChild.textContent = s.keyLocked
    ? "原调已锁定"
    : keyName(s.key);
  $("key").title = s.keyLocked
    ? (vocalOnly() ? "原唱引导" : "伴奏和原唱引导") +
      "保持原调。点击解锁手动移调"
    : "恢复并锁定原调";
  const punch = s.record?.punch;
  $("record").disabled = s.busy;
  $("record").title = punch
    ? "提前结束，到确认窗口试听或重录"
    : s.record
      ? "停止并保存已录到的部分"
      : "从歌曲开头录制，保留之前的版本";
  $("record").classList.toggle("busy", !!s.record);
  $("record").innerHTML =
    "<span></span>" + (punch ? "结束这遍" : s.record ? "停止并保存" : "录整首");
  $("restartPunch").hidden = $("cancelPunch").hidden = !punch;
  $("restartPunch").disabled = $("cancelPunch").disabled = s.busy;
  $("sources").hidden = $("home").hidden = $("play").hidden = !!punch;
  $("level").hidden = !s.record;
  const playing = engine.active && !s.record;
  icon($("play").firstElementChild, playing ? "pause" : "play");
  $("play").setAttribute("aria-label", playing ? "暂停" : "播放");
  document.querySelectorAll("[data-source]").forEach((b) => {
    const n = b.dataset.source;
    b.classList.toggle("selected", n === s.source);
    b.setAttribute("aria-pressed", n === s.source);
    b.disabled =
      lock || (n === "raw" && !has) || (n === "voice" && !s.take?.preset);
  });
  $("gain").disabled = $("shift").disabled = lock || !has;
  $("phraseTools").hidden = !has;
  $("onlyTuned").disabled =
    lock || (!s.adjustedOnly && !s.edits.some((e) => e.shift));
  $("audition").hidden = !has;
  syncPreset();
  $("preset").disabled = lock || !s.available.size;
  $("generate").disabled = lock || !has || !s.available.has($("preset").value);
  $("generate").lastElementChild.textContent = s.take?.preset
    ? "生成新版本"
    : "生成变声版";
  $("modelStatus").textContent = modelStatus();
  refreshRange();
  $("takes").disabled = lock || !s.song.takes.length;
  $("review").disabled =
    lock || !s.score?.lines.some((l) => l.status === "review");
  $("offset").disabled = lock;
  segmentControls(lock);
}
function stop() {
  if (!engine.active || s.record) return;
  s.pos = clamp(engine.time, 0, s.song.seconds);
  engine.stop();
  endAudition();
  previewShifts(s.edits);
  cancelAnimationFrame(frame);
  status();
  controls();
  paint();
}
async function task(msg, fn) {
  if (s.busy) return;
  s.busy = true;
  controls();
  status(msg);
  try {
    await fn();
  } catch (e) {
    engine.stop();
    s.record = null;
    toast(errorText(e));
    console.error(e);
  } finally {
    s.busy = false;
    if (!engine.active) status();
    controls();
    paint();
  }
}
function labelAt(index) {
  return s.practice[index].label;
}
function rebuildPractice() {
  s.practice = practiceRows(s.song);
  delete $("punchEnd").dataset.song;
  options($("clips"), [
    ["", "段落定位"],
    ["0", "前奏"],
    [String(s.practice[0].start), "第一句"],
    ...s.song.clips.map((r) => [String(r.start), r.title]),
  ]);
}
function text(id, str) {
  if ($(id).textContent !== str) $(id).textContent = str;
}
function words(pos) {
  const r = s.practice[s.line];
  const [now, next] = lyricPair(r, s.song.lyrics, pos);
  const wait = r.start - pos;
  const ended = pos > s.practice.at(-1).end + 0.5;
  const cue =
    s.record && pos < s.record.start
      ? "准备录音 · " + Math.ceil(s.record.start - pos)
      : ended
        ? "尾奏"
        : wait > 0.05
          ? wait > 4
            ? "距开唱 " + time(Math.ceil(wait))
            : "准备 · " + Math.ceil(wait)
          : "第 " + (s.line + 1) + " 句";
  const entry = "第 " + (s.line + 1) + " 句 · 起音 " + shiftedNote(r.refNote);
  text("cue", !engine.active && !ended && r.refNote ? entry : cue);
  text("now", ended ? s.song.title : now);
  text("next", ended ? "" : next);
}
function valueLabel(input) {
  let v = Number(input.value);
  const suffix =
    { offset: " ms", reverb: "%", shift: " 半音" }[input.id] || " dB";
  input.nextElementSibling.textContent =
    v === -60 ? "关闭" : (input.id === "reverb" ? v : sign(v)) + suffix;
}
function selectedSegment(start, end = null) {
  return segmentRange(s.song, s.practice, start, end);
}

function placeSegment(range) {
  s.segmentMode = true;
  s.panView = null;
  s.range = range;
  s.cutView = range.manual ? null : fitCut(s.song, range);
  s.pos = range.start;
  s.line = range.first;
}

function showSegment(range) {
  if (!range) return toast("请在歌尾前至少留出 0.25 秒。");
  stop();
  placeSegment(range);
  editor(true);
  controls();
  paint();
}

function segmentControls(lock) {
  const mode = !!s.segmentMode;
  const part = candidate(s.take);
  const ready = part?.status === "preview";
  // A segment is always converted before acceptance, using its parent's model.
  const canContinue = s.available.has(basisPreset() || s.renderPreset);
  $("segments").hidden = !mode;
  $("startSegments").hidden = mode || !!s.record;
  $("startSegments").disabled = lock || !canContinue;
  $("startSegments").title = canContinue
    ? ""
    : "分段录制需要可用的变声模型。可用「录这句」或「补唱」保存原声。";
  $("record").hidden = !!part;
  $("from").hidden = mode || !!s.record;
  $("customToggle").hidden = mode;
  $("punch").hidden = mode;
  $("segmentReview").hidden = !part || !!s.job;
  $("manualStop").hidden = !mode || !!part;
  $("cutRecord").hidden = $("clearCut").hidden = mode;
  $("export").disabled = lock || !s.take || !!part;
  $("export").title = part ? "采用后可导出整首" : "";
  if (!mode) return;

  const parts = s.take?.parts || [];
  const picker = $("parts");
  if (picker.dataset.version !== (s.take?.id || "-")) {
    options(picker, [
      ["", "已采用 " + parts.length + " 段"],
      ...parts.map(([a, b], i) => [
        i,
        "第 " + (i + 1) + " 段 · " + cutTime(a) + " – " + cutTime(b),
      ]),
    ]);
    picker.dataset.version = s.take?.id || "-";
  }
  picker.disabled = lock || !parts.length || !!part;
  $("blankSegments").hidden = !s.take || !!part || !!s.record;
  $("leaveSegments").textContent = part ? "不采用" : "退出分段";
  // Keep the approved backing key and model for the entire pass.
  for (const id of ["lower", "key", "raise"]) $(id).disabled = true;
  if (s.take?.preset || s.take?.basis) $("preset").disabled = true;
  if (part) {
    $("gain").disabled = $("shift").disabled = $("tune").disabled = true;
    $("generate").disabled = lock || ready || !canContinue;
    $("advanceSegment").disabled = $("retrySegment").disabled =
      lock || !canContinue;
    $("keepSegment").hidden = !ready;
    $("advanceSegment").hidden = ready && s.song.seconds - part.end < 0.25;
    text("advanceSegment", ready ? "采用并继续" : "生成这段");
    text("replaySegment", ready ? "重听变声" : "听原声");
    text(
      "segmentState",
      (ready ? "待采用" : "已录") +
        " · " +
        cutTime(part.start) +
        " – " +
        cutTime(part.end),
    );
    return;
  }
  $("record").innerHTML =
    "<span></span>" + (s.record ? "停止并生成" : "录这段");
  $("record").title = s.record
    ? "结束录制，自动生成这段并试听"
    : "在当前选区录制并自动生成";
  text(
    "segmentState",
    (s.take ? "接着当前版本录" : "新录音") + " · " + models[$("preset").value],
  );
}

function listenSegment(margin = 0) {
  const part = candidate(s.take);
  if (!part || s.busy || s.record) return;
  const range = selectedSegment(part.start, part.end);
  return play(
    s.take.preset ? "voice" : "raw",
    Math.max(0, part.start - margin),
    Math.min(s.song.seconds, part.end + margin),
    true,
    false,
    range,
  );
}

async function restoreBase(retry) {
  const part = candidate(s.take);
  stop();
  if (!part) {
    s.segmentMode = false;
    s.range = s.cutView = null;
    editor();
    controls();
    paint();
    return;
  }
  const preset = $("preset").value;
  const range = selectedSegment(part.start, part.manualStop ? null : part.end);
  let restored = false;
  await task("正在返回上一版…", async () => {
    // Always branch from the parent of the microphone take. Starting a
    // shorter retry from its rejected preview would retain the first tail.
    const raw = await takeInfo(s.song, s.take.raw);
    await openTake(raw.parent, part.start, true);
    if (retry) {
      placeSegment(range);
      editor(true);
    }
    restored = true;
  });
  if (retry && restored) record("line", preset);
}

function acceptSegment(advance) {
  if (candidate(s.take)?.status !== "preview") return;
  stop();
  task("正在保存这一段…", async () => {
    const take = await api("/api/accept-segment", {
      song: s.song.id,
      id: s.take.id,
    });
    s.song.takes = [take, ...s.song.takes.filter((t) => t.id !== take.id)];
    s.take = take;
    s.source = "voice";
    delete $("parts").dataset.version;
    const next = advance && selectedSegment(take.segment.end);
    if (next) placeSegment(next);
    else {
      s.segmentMode = false;
      s.panView = s.range = s.cutView = null;
      s.pos = take.segment.start;
      selectLine(s.pos);
    }
    takeMenu();
    editor(true);
    toast(
      next
        ? "已采用。下一段从这里接唱，也可以重新选位置。"
        : "已采用并保存，可试听或导出整首。",
    );
  });
}

function bindSegments() {
  $("startSegments").onclick = () => {
    stop();
    const range = s.range;
    const start =
      s.take?.segment?.status === "accepted" &&
      s.pos === s.take.spans[0][0] &&
      s.song.seconds - s.take.segment.end >= 0.25
        ? s.take.segment.end
        : s.pos;
    showSegment(
      range.custom || range.last > range.first
        ? selectedSegment(range.start, Math.min(s.song.seconds, range.end))
        : selectedSegment(start),
    );
  };
  $("parts").onchange = (e) => {
    if (e.target.value === "") return;
    const [a, b] = s.take.parts[+e.target.value];
    e.target.value = "";
    showSegment(selectedSegment(a, b));
  };
  $("preset").onchange = () => {
    s.renderPreset = $("preset").value;
    controls();
  };
  $("blankSegments").onclick = () => {
    stop();
    const range = s.range;
    task("正在准备空白人声轨…", async () => {
      await openTake(null, range.start);
      placeSegment(range);
      editor(true);
      toast("已切到空白人声轨，之前的版本仍可选。");
    });
  };
  $("leaveSegments").onclick = () => restoreBase(false);
  $("freeEnd").onchange = (e) => {
    const { start } = s.range;
    showSegment(
      selectedSegment(
        start,
        e.target.checked
          ? null
          : Math.min(s.song.seconds, suggestedEnd(start, s.song, s.practice)),
      ),
    );
  };
  $("retrySegment").onclick = () => restoreBase(true);
  $("replaySegment").onclick = () => listenSegment();
  $("replayJoin").onclick = () => listenSegment(1);
  $("advanceSegment").onclick = () => {
    if (candidate(s.take)?.status === "raw") $("generate").click();
    else acceptSegment(true);
  };
  $("keepSegment").onclick = () => acceptSegment(false);
}

function refreshRange() {
  if (!s.song) return;
  const part = candidate(s.take);
  if (part) s.range = selectedSegment(part.start, part.end);
  else if (s.segmentMode && !s.range?.custom) {
    const line = s.practice[s.line];
    s.range =
      selectedSegment(line.start, Math.min(line.end, s.song.seconds)) ||
      selectedSegment(line.start);
    s.cutView = s.range && !s.range.manual ? fitCut(s.song, s.range) : null;
  }
  const fixed = s.record?.punch || s.audition || (s.range?.custom && s.range);
  const r = fixed || s.range;
  const first = fixed?.first ?? s.line;
  const last = r?.first === first ? r.last : first;
  const custom = !!r?.custom;
  const selector = $("punchEnd");
  if (
    !custom &&
    (selector.dataset.song !== s.song.id ||
      +selector.dataset.first !== first ||
      !selector.options.length)
  ) {
    selector.dataset.song = s.song.id;
    selector.dataset.first = first;
    options(
      selector,
      s.practice
        .slice(first)
        .map((_, n) => [
          String(first + n),
          n
            ? "至第 " + (first + n + 1) + " 句 · " + labelAt(first + n)
            : "仅本句",
        ]),
    );
  }
  selector.hidden = $("lineRangeLabel").hidden = custom;
  $("customSpan").hidden = !custom || s.segmentMode;
  $("cutBar").hidden = !custom || !!part || !!s.record?.segment;
  $("punchEnd").parentElement.hidden = s.segmentMode;
  $("customToggle").setAttribute("aria-pressed", String(custom));
  $("customToggle").lastElementChild.textContent = custom
    ? "回到整句"
    : "自选片段";
  if (custom) {
    s.range = {
      first,
      last,
      start: r.start,
      end: r.end,
      custom: true,
      manual: !!r.manual,
    };
    $("freeEnd").checked = !!r.manual;
    $("cutEnd").parentElement.hidden = $("cutLength").hidden = !!r.manual;
    const a = cutTime(r.start),
      b = cutTime(r.end);
    text("customSpan", a + " – " + b);
    text("cutLength", (r.end - r.start).toFixed(2) + " 秒");
    for (const [id, value] of [
      ["cutStart", a],
      ["cutEnd", b],
    ]) {
      if (document.activeElement !== $(id)) $(id).value = value;
    }
    text("cutRecord", s.take ? "补唱选段" : "录制选段");
    $("joinPreview").hidden = !s.take || !!r.manual;
  } else {
    s.range = {
      first,
      last,
      start: s.practice[first].start,
      end: Math.min(s.practice[last].end, s.song.seconds),
    };
    selector.value = String(last);
    selector.title = selector.selectedOptions[0]?.text || "";
  }
  const many = last > first;
  for (const b of $("list").children) {
    const i = Number(b.dataset.i);
    b.classList.toggle("inRange", (many || custom) && first <= i && i <= last);
  }
  text("audition", custom || many ? "听这段" : "听这句");
  $("punch").lastElementChild.textContent =
    (s.take ? "补唱" : "录") +
    (custom ? "选段" : many ? " " + (last - first + 1) + " 句" : "这句");
  text(
    "editHint",
    s.segmentMode
      ? part
        ? "试听后选择采用或重录。未采用的片段不会带入下一段。"
        : "点波形选起点，拖选音高图可定终点。录完自动生成并试听。"
      : custom
        ? "在音高图拖选或拖动两端。点「起点」「终点」可取播放位置。音量和移调仍按句设置。"
        : s.take
          ? "可在音高图上拖选句中片段。补唱后可试听或重录，确认再保存。"
          : "选一句作为起点，或在音高图上拖选片段。",
  );
}
function editor(scroll = false) {
  const i = s.line,
    row = s.song.lines[i],
    e = s.edits.find((e) => e.i === i);
  text("lineLabel", "第 " + (i + 1) + " 句");
  refreshRange();
  const oldValue = shiftAt(s.before?.edits, i),
    newValue = shiftAt(s.take?.edits, i);
  $("compareRow").hidden = !s.before || oldValue === newValue;
  text("diffLabel", sign(oldValue) + " → " + sign(newValue) + " 半音");
  for (const id of ["gain", "shift"]) {
    $(id).value = e?.[id] || 0;
    valueLabel($(id));
  }
  const pane = $("list");
  pane.querySelector(".active")?.classList.remove("active");
  const current = pane.querySelector('[data-i="' + i + '"]');
  if (current) {
    current.classList.add("active");
    if (scroll) {
      const top =
        current.getBoundingClientRect().top - pane.getBoundingClientRect().top;
      if (top < 0 || top + 39 > pane.clientHeight)
        pane.scrollTop += top - pane.clientHeight / 2 + 20;
    }
  }
  $("issues").replaceChildren();
  const analysis = s.score?.lines[i];
  for (const item of analysis?.issues || []) {
    const b = document.createElement("button");
    b.className = "plain";
    b.textContent =
      "▷ " +
      time(item.start) +
      " · " +
      (item.cents > 0 ? "偏高 " : "偏低 ") +
      Math.abs(item.cents) +
      " 音分" +
      (item.targetNote ? " · " + item.sungNote + " → " + item.targetNote : "");
    b.onclick = () =>
      play(
        "raw",
        Math.max(row.start, item.start - 0.65),
        Math.min(row.end, item.end + 0.65),
        true,
      );
    b.disabled = s.busy || !!s.record;
    $("issues").append(b);
  }
}
function shiftedNote(note) {
  const name = note.slice(0, -1);
  if (!note || !noteNames.includes(name)) return note;
  const n = noteNames.indexOf(name) + 12 * (Number(note.at(-1)) + 1) + s.key;
  return noteNames[n % 12] + (Math.floor(n / 12) - 1);
}
function listing() {
  const rows = s.practice,
    score = s.score,
    items = $("list");
  const labels = {
    ok: "稳定",
    review: "待复听",
    uncertain: "待确认",
    empty: "未唱",
  };
  const review = score?.lines.filter((l) => l.status === "review").length || 0;
  if (!review) s.filter = false;
  $("review").classList.toggle("active", s.filter);
  text("review", s.filter ? "显示全部" : "只看待复听");
  const changed = s.edits.filter((e) => e.shift).length;
  if (!changed) s.adjustedOnly = false;
  text("onlyTuned", s.adjustedOnly ? "显示全部" : "只看已调");
  text(
    "count",
    s.filter
      ? review + " 句"
      : s.adjustedOnly
        ? changed + " 句"
        : "共 " + rows.length + " 句",
  );
  tuningBadges();
  text(
    "summary",
    !score
      ? "点一句定位，录完会标出持续唱偏的位置。"
      : score.matched
        ? (vocalOnly() ? "原声相对原唱 " : "原声相对伴奏 ") +
          sign((score.shift - s.key).toFixed(1)) +
          " 半音，扣除后 " +
          review +
          " 句待复听"
        : vocalOnly()
          ? score.reason?.replaceAll("伴奏", "原唱")
          : score.reason,
  );
  $("followBox").hidden = !score?.matched;
  $("follow").checked = s.follow;
  items.replaceChildren();
  rows.forEach((row, i) => {
    const tag = score?.lines[i].status;
    if (s.filter && tag !== "review") return;
    if (s.adjustedOnly && !shiftAt(s.edits, i)) return;
    const b = document.createElement("button");
    b.dataset.i = i;
    b.className = tag || "";
    const title = labelAt(i);
    b.innerHTML = "<time></time><span></span><em></em><small></small>";
    b.querySelector("em").textContent = shiftLabel(i);
    b.firstChild.textContent = time(row.start);
    b.children[1].textContent = title;
    b.title = title;
    b.lastChild.textContent = labels[tag] || shiftedNote(row.refNote);
    b.onclick = () => {
      if (!s.busy && !s.record) {
        stop();
        s.panView = null;
        s.range = null;
        s.line = i;
        s.pos = row.start;
        editor();
        controls();
        paint();
      }
    };
    items.append(b);
  });
  editor(true);
}
function selectLine(pos) {
  const next = s.practice.findIndex((r) => r.end > pos);
  const i = next < 0 ? s.practice.length - 1 : next;
  if (i !== s.line) {
    s.line = i;
    editor(true);
  }
}
function paint(pos = s.pos) {
  if (!s.song) return;
  words(pos);
  roll(s, pos);
  timeline(s, Math.max(0, pos));
}
function animate(playback = null) {
  if (!engine.active) return;
  const t = s.record
    ? engine.time - engine.latency
    : Math.max(engine.left, engine.time);
  if (!s.record || t >= s.record.start) selectLine(t);
  if (playback) {
    // Only the rendered take (including "调整前") supplies the audible shift.
    const at = t - engine.delay;
    const move = playback.edits.find((e) => at >= e.start && at < e.end)?.shift;
    text(
      "status",
      playback.label +
        " · " +
        (move ? "人声 " + sign(move) + " 半音" : "人声未移调") +
        (vocalOnly() ? " · 清唱 · 录制时" : " · 伴奏") +
        keyName(s.key),
    );
  }
  if (s.record && engine.work) {
    const f = engine.pitch();
    const i = Math.round(t * 100);
    if (t >= s.record.start) {
      for (let j = Math.max(i - 8, s.last + 1); j <= i; j++) s.live[j] = f;
      s.last = i;
    }
    $("level").value = Math.min(1, engine.level * 5);
    status(
      t < s.record.start
        ? vocalOnly()
          ? "就要开始了，请准备跟唱。"
          : "就要开始了，跟着伴奏进。"
        : "正在录音 · " + time(t - s.record.start),
    );
  }
  paint(t);
  frame = requestAnimationFrame(() => animate(playback));
}
function seek(t) {
  if (s.busy || s.record) return;
  if (s.segmentMode && !candidate(s.take)) {
    showSegment(selectedSegment(Math.round(t * 100) / 100));
    return;
  }
  s.panView = null;
  const active = engine.active;
  stop();
  s.pos = clamp(t, 0, s.song.seconds);
  selectLine(s.pos);
  paint();
  if (active) play();
}
function endAudition() {
  if (!s.audition) return;
  const { first, start } = s.audition;
  s.audition = null;
  s.pos = start;
  s.line = first;
  editor(true);
}
function play(
  kind = s.source,
  start = s.pos,
  end = s.song.seconds,
  solo = false,
  compare = false,
  range = null,
) {
  if (s.record || s.busy) return;
  stop();
  s.panView = null;
  if (start >= end - 0.025) start = 0;
  if (kind !== "vocal") s.source = kind;
  s.pos = start;
  selectLine(start);
  const take = compare ? s.before : s.take;
  previewShifts(kind === "voice" ? take.edits : []);
  return task("正在准备音轨…", async () => {
    await engine.start({
      song: s.song.id,
      key: s.key,
      take: take?.id,
      kind,
      start,
      end,
      levels: levels(kind, take),
      edits: fullEdits(),
      onFinish: () => {
        s.pos = solo ? start : end;
        endAudition();
        previewShifts(s.edits);
        selectLine(s.pos);
        controls();
        paint();
        status();
      },
    });
    s.audition = range;
    if (kind === "voice") {
      animate({
        label: compare ? "调整前" : models[take.preset],
        edits: take.edits,
      });
      return;
    }
    status(
      {
        original: $("originalSource").textContent,
        backing: $("backingSource").textContent,
        vocal: "原唱人声",
        raw: vocalOnly() ? "我的原声 · 清唱" : "我的原声 · 伴奏",
      }[kind] +
        " · " +
        keyName(s.key),
    );
    animate();
  });
}
function options(el, pairs) {
  el.replaceChildren(
    ...pairs.map(([value, label]) => new Option(label, value)),
  );
}
function modelMenu({ presets, message }) {
  const installed = modelOrder.filter((id) => presets.includes(id));
  s.available = new Set(installed);
  s.defaultPreset = s.renderPreset = installed[0] || "";
  const groups = [
    ["同句引导", guidedModels],
    ["独立变声", localModels],
  ];
  const menu = [];
  for (const [label, entries] of groups) {
    const items = Object.entries(entries).filter(([id]) => s.available.has(id));
    if (!items.length) continue;
    const group = document.createElement("optgroup");
    group.label = label;
    options(group, items);
    menu.push(group);
  }
  if (!menu.length) menu.push(new Option("暂无可用模型", ""));
  $("preset").replaceChildren(...menu);
  $("preset").disabled = !s.available.size;
  const notice = message || (!s.available.size ? "本机尚未配置变声模型。" : "");
  for (const id of ["modelNotice", "setupNotice"]) {
    text(id, notice);
    $(id).hidden = !notice;
  }
  syncPreset();
}
function basisPreset() {
  return (
    s.take?.preset ||
    (s.take?.basis && s.song.takes.find((t) => t.id === s.take.basis)?.preset)
  );
}
function syncPreset() {
  // Playback uses the stored take. Only continuing a segment temporarily
  // pins generation to its parent, so accepted sections keep their voice.
  const preset = (s.segmentMode && basisPreset()) || s.renderPreset;
  $("preset").value = s.available.has(preset) ? preset : "";
}
function modelStatus() {
  const preset = $("preset").value;
  const base = basisPreset();
  if (!s.available.size) return "可录音、混音和导出原声";
  if (!preset) return "此段原模型不可用";
  if (base && base !== preset) return "生成时重做已录人声";
  if (s.segmentMode && base) return "分段沿用当前模型";
  if (pending()) return "移调待生成";
  if (preset === "svc_stage") return "参考原唱轻重 · 不自动移调";
  if (preset === "svc_mine") return "同句引导 · 跟随你的力度";
  return "本机模型";
}
function songMenu(songs) {
  const groups = new Map();
  for (const song of songs) {
    const kind = song.version.replace(/^\d{4}\s+/, "") || "其他";
    if (!groups.has(kind)) groups.set(kind, []);
    groups.get(kind).push(song);
  }
  $("songs").replaceChildren(
    ...Array.from(groups, ([kind, tracks]) => {
      const group = document.createElement("optgroup");
      group.label = kind + " · " + tracks.length + " 首";
      tracks.sort((a, b) => b.version.localeCompare(a.version));
      options(
        group,
        tracks.map((t) => [t.id, t.title + " · " + t.version]),
      );
      return group;
    }),
  );
}
function takeMenu() {
  options($("takes"), [
    ["", "新录音"],
    ...s.song.takes.map((t) => {
      const date = new Date(t.created * 1000);
      const stamp =
        date.getMonth() +
        1 +
        "/" +
        date.getDate() +
        " " +
        date.toTimeString().slice(0, 8);
      return [
        t.id,
        stamp +
          " · " +
          ({ raw: "分段原声 · ", preview: "待采用 · ", accepted: "已采用 · " }[
            t.segment?.status
          ] || "") +
          (models[t.preset] || t.name) +
          " · " +
          keyName(t.key) +
          (t.id === s.take?.id &&
          s.take.preset &&
          s.take.edits.some((e) => e.shift)
            ? " · 逐句移调"
            : ""),
      ];
    }),
  ]);
  $("takes").value = s.take?.id || "";
}
// Keep full entries in the same list as initial summaries. Confirmation
// replaces the preview entry with the new metadata for that version.
async function takeInfo(song, id) {
  const entry = song.takes.find((t) => t.id === id);
  if (entry?.raw) return entry;
  const meta = await api(takePath(id, "info"));
  if (entry) Object.assign(entry, meta);
  else song.takes.unshift(meta);
  return meta;
}
let selection = 0,
  analysis;
async function loadScore(song, take, view, background) {
  // Derived takes share both the pending analysis and its result. Keep only
  // the current recording in memory and retry failures on a manual reopen.
  if (
    analysis?.song !== song ||
    analysis.raw !== take.raw ||
    (analysis.failed && !background)
  ) {
    if (!background) status("正在分析麦克风原声…");
    analysis = {
      song,
      raw: take.raw,
      request: api(takePath(take.id, "score")).then((score) => ({
        score,
        advice: phraseAdvice(song, score, take.key),
      })),
    };
  }
  try {
    const result = await analysis.request;
    if (selection !== view || s.song !== song) return;
    s.score = result.score;
    s.advice = result.advice;
  } catch {
    if (selection !== view || s.song !== song || analysis.failed) return;
    analysis.failed = true;
    toast("录音已保存，暂时无法分析音高。");
    return;
  }
  if (
    !background &&
    !s.range?.custom &&
    s.score.lines[s.line].status === "empty" &&
    s.practice[s.line + 1]?.start - s.pos < 0.45
  ) {
    s.pos = s.practice[s.line + 1].start;
    selectLine(s.pos);
  }
  listing();
  if (!s.busy) controls();
  if (!engine.active) paint();
}
async function openTake(id, position = null, background = false) {
  const song = s.song,
    view = ++selection;
  const take = id ? await takeInfo(song, id) : null;
  if (selection !== view || s.song !== song) return;
  s.panView = null;
  engine.clear();
  s.take = take;
  if (s.segmentMode) s.range = s.cutView = null;
  const part = candidate(take);
  s.segmentMode = !!part;
  if (part) placeSegment(selectedSegment(part.start, part.end));
  syncPreset();
  const draft = id && sessionStorage.getItem("draft-" + id);
  s.edits = draft
    ? JSON.parse(draft)
    : (s.take?.edits || []).map(({ i, gain, shift }) => ({ i, gain, shift }));
  s.source = s.take?.preset ? "voice" : id ? "raw" : "backing";
  s.key = s.take?.key ?? s.key;
  if (s.take) s.keyLocked = s.key === 0;
  s.follow = false;
  s.filter = false;
  s.adjustedOnly = false;
  s.advice = [];
  s.before = null;
  s.score = null;
  s.pos =
    part?.start ??
    position ??
    (s.take ? s.take.spans[0][0] : Math.max(0, s.practice[0].start - 1.35));
  selectLine(s.pos);
  takeMenu();
  listing();
  paint();
  if (!take) return;
  const scoring = loadScore(song, take, view, background);
  if (take.preset && song.takes.find((t) => t.id === take.parent)?.preset) {
    const parent = await takeInfo(song, take.parent).catch(() => null);
    if (selection !== view || s.song !== song) return;
    if (
      parent?.raw === take.raw &&
      parent.preset === take.preset &&
      parent.key === s.key
    ) {
      s.before = parent;
      editor();
    }
  }
  if (!background) await scoring;
}
async function loadSong(id) {
  const song = await api("/api/song/" + id);
  const wasVocalOnly = vocalOnly();
  s.song = song;
  setBackingMode(wasVocalOnly);
  s.renderPreset = s.defaultPreset;
  rebuildPractice();
  s.range = null;
  s.key = 0;
  s.keyLocked = true;
  s.peaks = null;
  s.line = 0;
  $("songs").value = id;
  sessionStorage.setItem("song", id);
  text("title", song.title);
  text("version", song.version);
  text("duration", time(song.seconds));
  text("total", time(song.seconds));
  $("wave").setAttribute("aria-valuemax", Math.ceil(song.seconds));
  text("lyricsStatus", song.lyrics?.length ? "编辑歌词" : "导入歌词");
  const notes = song.hz
    .filter((h) => h > 0)
    .map((h) => 69 + 12 * Math.log2(h / 440))
    .sort((a, b) => a - b);
  s.bounds = [
    Math.floor(notes[Math.floor(notes.length * 0.003)]) - 4,
    Math.ceil(notes[Math.floor(notes.length * 0.997)]) + 4,
  ];
  await openTake(defaultVersion(song.takes));
  const wavePath =
    "/api/track/" + id + (vocalOnly() ? "/vocal/0" : "/backing/0");
  s.peaks = peaks(await engine.buffer(wavePath));
  if (s.key) engine.cache.delete(wavePath);
  paint();
}
function download(blob, filename) {
  const a = document.createElement("a"),
    link = URL.createObjectURL(blob);
  a.href = link;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(link), 30000);
}
function running(job) {
  return job?.state === "working" || job?.state === "cancelling";
}
async function cancelJob() {
  const id = s.job;
  if (!id || s.cancelling) return;
  s.cancelling = id;
  $("cancelJob").disabled = true;
  status("正在停止本次生成…");
  try {
    await api("/api/cancel", { id });
  } catch (e) {
    if (s.job === id) {
      s.cancelling = null;
      $("cancelJob").disabled = false;
      toast(errorText(e));
    }
  }
}
async function poll(job, started = null) {
  const id = job.id;
  const view = selection;
  let first = true;
  s.job = id;
  if (candidate(s.take)) $("segmentReview").hidden = true;
  $("cancelJob").hidden = false;
  $("cancelJob").scrollIntoView({ block: "nearest" });
  try {
    while (job?.id === id && running(job)) {
      const stopping = s.cancelling === id || job.state === "cancelling";
      $("cancelJob").disabled = stopping;
      const phase =
        job.progress < 0.03
          ? "定位人声"
          : job.progress < 0.12
            ? "准备模型"
            : job.progress < 0.95
              ? "分段变声"
              : "合并保存";
      const progress = Math.min(99, Math.round(job.progress * 100)) + "%";
      const elapsed =
        started === null
          ? ""
          : " · 已用 " +
            Math.floor((performance.now() - started) / 1000) +
            " 秒";
      const label = stopping ? "正在取消" : phase + " " + progress;
      text("status", label + elapsed);
      text("modelStatus", label);
      const delay = first || stopping || job.progress >= 0.95 ? 120 : 500;
      first = false;
      await new Promise((r) => setTimeout(r, delay));
      job = await api("/api/job");
    }
  } finally {
    $("cancelJob").hidden = true;
    s.job = s.cancelling = null;
  }
  if (!job || job.id !== id) throw Error("请在版本列表查看结果。");
  if (job.state === "cancelled")
    return toast("已取消生成，原声已保留，可以继续补唱。");
  if (job.state === "error") throw Error(job.error);
  if (s.song.id === job.song && selection === view)
    await openTake(job.result, s.pos, true);
  if (candidate(s.take)?.status === "preview") return;
  toast("变声版已保存，原声仍可切换。");
}
async function generate(preset = $("preset").value) {
  if (!s.available.has(preset)) return toast("所选模型不可用，原声已保留。");
  const started = performance.now();
  const job = await api("/api/render", {
    song: s.song.id,
    id: s.take.id,
    preset,
    edits: s.edits,
  });
  await poll(job, started);
}
async function saveTake(params, data, renderPreset = null) {
  const song = s.song,
    view = selection;
  const header = {
    "X-Stage": encodeURIComponent(
      JSON.stringify({ song: s.song.id, key: s.key, ...params }),
    ),
  };
  const meta = await api("/api/capture", data, header);
  s.pending = null;
  song.takes.unshift(meta);
  if (s.song !== song || selection !== view) return;
  await openTake(meta.id, params.start, !!renderPreset);
  if (s.song !== song || s.take !== meta) return;
  if (renderPreset) {
    status("正在准备变声…");
    await generate(renderPreset);
  } else toast("原声已另存，可以逐句复听或混音导出。");
}
function commitTake(params, blob, interrupted, renderPreset) {
  s.pending = blob;
  return task("正在保存新录音…", async () => {
    try {
      if (interrupted && params.parent)
        throw Error("输入中断，原句保留，录到的部分已单独下载。");
      await saveTake(params, blob, renderPreset);
      if (interrupted) toast("输入中断，已另存收到的部分。");
    } catch (e) {
      if (s.pending && blob.size > 22050)
        download(blob, s.song.title + "-录音备份.wav");
      s.pending = null;
      throw e;
    }
  });
}
function restorePunch({ first, last, source, start, end, custom, manual }) {
  s.range = { first, last, start, end, custom, manual };
  s.source = source;
  s.line = first;
  s.pos = start;
  editor(true);
  controls();
  paint();
  status();
}
function abandonPunch(retry) {
  const punch = s.record?.punch;
  if (!punch || s.busy) return;
  engine.cancelCapture();
  cancelAnimationFrame(frame);
  s.record = null;
  restorePunch(punch);
  if (retry) record("line", punch.preset);
  else toast("已取消补唱，之前的版本保持不变。");
}
function reviewPunch(punch, params, blob) {
  const { first, last, preset } = punch;
  const base = basisPreset();
  const modal = $("punchReview");
  s.pending = blob;
  const duration = (blob.size - 44) / (2 * engine.ctx.sampleRate);
  const partial = duration < params.end - params.start - 0.02;
  const lines = first === last ? first + 1 : first + 1 + "–" + (last + 1);
  text(
    "punchTitle",
    punch.custom ? "确认补唱选段" : "第 " + lines + " 句 · 确认补唱",
  );
  text(
    "punchExcerpt",
    (punch.custom
      ? cutTime(params.start) +
        " – " +
        cutTime(Math.min(params.end, params.start + duration)) +
        "\n"
      : "") +
      labelAt(first) +
      (last > first ? " … " + labelAt(last) : ""),
  );
  text(
    "punchDuration",
    duration.toFixed(2) + (vocalOnly() ? " 秒 · 我的清唱" : " 秒 · 原声与伴奏"),
  );
  const canRender = s.available.has(preset);
  $("renderPunch").disabled = $("renderPunch").hidden = !canRender;
  text("keepPunch", canRender ? "只保存" : "保存原声");
  const next = canRender
    ? "选「只保存」可等几段都补好再一起生成。当前模型为「" +
      models[preset] +
      "」。" +
      (base && base !== preset ? "切换模型后会重新生成已录的全部人声。" : "")
    : "保存原声后可继续补唱、混音或导出。";
  text(
    "punchHint",
    (partial ? "已提前结束，只替换实际录到的原声。" : "这遍还没保存。") + next,
  );
  $("previewJoin").hidden = !params.parent;
  let preview, playingButton;
  function stopPreview() {
    preview?.abort();
    preview = null;
    playingButton = null;
    text("previewPunch", "▷ 试听这遍");
    text("previewJoin", "▷ 听衔接");
  }
  stopPreview();
  $("previewPunch").onclick = $("previewJoin").onclick = async (event) => {
    const id = event.currentTarget.id;
    if (playingButton === id) return stopPreview();
    stopPreview();
    playingButton = id;
    preview = new AbortController();
    const { signal } = preview;
    text(id, "停止试听");
    try {
      await engine.listenDraft(
        blob,
        "/api/track/" + s.song.id + "/backing/" + s.key,
        params.start,
        levels("raw"),
        signal,
        stopPreview,
        id === "previewJoin" ? takePath(params.parent, "raw") : null,
      );
    } catch (e) {
      if (!signal.aborted) {
        stopPreview();
        text("punchHint", errorText(e));
      }
    }
  };
  function close() {
    stopPreview();
    s.pending = null;
    for (const button of modal.querySelectorAll("button"))
      button.onclick = null;
    modal.close();
  }
  modal.oncancel = (event) => event.preventDefault();
  $("discardPunch").onclick = close;
  $("redoPunch").onclick = () => {
    close();
    record("line", preset);
  };
  $("keepPunch").onclick = () => {
    close();
    commitTake(params, blob, false);
  };
  $("renderPunch").onclick = () => {
    close();
    commitTake(params, blob, false, preset);
  };
  modal.showModal();
}
function record(mode, preset = $("preset").value) {
  if (s.record) {
    engine.halt();
    $("record").disabled = true;
    return;
  }
  stop();
  if (candidate(s.take)) return;
  if (s.segmentMode) mode = "line";
  const punch = mode === "line" ? { ...s.range, source: s.source, preset } : null;
  // Keep the full song clock but skip the silent intro/outro on vocal-only takes.
  const wholeVocal = mode === "all" && vocalOnly();
  const start = punch?.start ?? (mode === "here" ? s.pos :
    wholeVocal ? Math.max(0, s.practice[0].start - 1.35) : 0);
  const end = punch?.end ?? (wholeVocal
    ? Math.min(s.song.seconds, s.practice.at(-1).end + 1.5)
    : s.song.seconds);
  if (
    Math.round((end - start) * engine.ctx.sampleRate) <
    engine.ctx.sampleRate / 4
  )
    return toast("请至少留出 0.25 秒。");
  const parent = mode === "line" ? s.take?.id : null;
  s.panView = null;
  const params = {
    start,
    end,
    parent,
    ...(s.segmentMode ? { segment: true, manualStop: !!punch.manual } : {}),
    edits: parent ? s.edits : [],
  };
  s.pos = start;
  s.source = "backing";
  if (punch) {
    s.line = punch.first;
    editor(true);
    document.querySelector(".stage").scrollIntoView({ block: "nearest" });
  } else {
    s.range = null;
    selectLine(start);
  }
  task("正在准备录音，请允许使用麦克风…", async () => {
    await engine.start({
      song: s.song.id,
      key: s.key,
      kind: "backing",
      start,
      end,
      record: true,
      levels: levels("backing"),
      edits: [],
      onFinish: (blob, interrupted) => {
        s.record = null;
        cancelAnimationFrame(frame);
        if (punch) restorePunch(punch);
        if (blob.size < 44 + 0.5 * engine.ctx.sampleRate) {
          controls();
          paint();
          status();
          toast(
            interrupted
              ? "输入中断，未收到音频。"
              : "录音不足 0.25 秒，已取消。",
          );
          return;
        }
        if (params.segment && !interrupted) {
          commitTake(params, blob, false, punch.preset).then(() => {
            if (candidate(s.take)?.status === "preview") listenSegment(0.35);
          });
        } else if (punch && !interrupted) reviewPunch(punch, params, blob);
        else commitTake(params, blob, interrupted);
      },
    });
    s.record = { ...params, punch };
    s.live = new Float32Array(s.song.hz.length);
    s.last = -1;
    animate();
  });
}
function key(step, relock = false) {
  if (s.keyLocked) return;
  const k = clamp(s.key + step, -6, 6);
  if (
    s.take &&
    !window.confirm(
      (vocalOnly()
        ? "录音绑定了当时的原唱引导调。"
        : "录音绑定了当时的伴奏调。") +
        "切换到 " +
        keyName(k) +
        " 会新开一条录音，旧版仍在版本列表。",
    )
  )
    return;
  stop();
  task(vocalOnly() ? "切换引导调…" : "切换伴奏调…", async () => {
    s.key = k;
    s.keyLocked = relock;
    await openTake(null, s.pos);
    toast(
      (vocalOnly() ? "" : "伴奏、") + "原唱引导与目标音高已同步到" + keyName(k),
    );
  });
}
function dialog(mode) {
  stop();
  const words = mode === "lyrics",
    file = mode === "import";
  $("lrcArea").hidden = !words;
  $("importArea").hidden = !file;
  text("dialogError", "");
  const kind = s.source === "raw" || !s.take?.preset ? "raw" : "voice";
  if (words) {
    text("dialogTitle", "校对歌词 · " + s.song.title);
    text(
      "explain",
      "每行以时间标签开头，例如 [00:12.50]，也可导入与此版本对应的 LRC。歌词只用于提示，音准按参考人声判断。",
    );
    $("lrc").value = s.song.lyrics
      .map(
        ([t, line]) =>
          "[" +
          time(Math.floor(Math.round(t * 100) / 100)) +
          "." +
          String(Math.round(t * 100) % 100).padStart(2, "0") +
          "]" +
          line,
      )
      .join("\n");
    $("lrcFile").value = "";
  } else if (file) {
    text("dialogTitle", "导入干声 · " + s.song.title);
    text(
      "explain",
      "选择本机 WAV 清唱。整轨起点填 0，短句填它在原曲里的起始秒数。会按当前" +
        (vocalOnly() ? "引导调" : "伴奏调") +
        "另存一个版本。",
    );
    $("file").value = "";
    $("start").value = 0;
    $("start").max = s.song.seconds - 0.25;
  } else {
    text("dialogTitle", $("exportLabel").textContent + " · " + s.song.title);
    text(
      "explain",
      s.song.version +
        " · " +
        keyName(s.key) +
        (vocalOnly() ? "\n无伴奏，不含原唱引导。仅导出" : "\n伴奏 + ") +
        (kind === "raw" ? "我的原声" : models[s.take.preset]) +
        "，包含音量、时差和混响。\n整首立体声 WAV · 44.1 kHz / 24 bit" +
        (pending() ? "\n还有移调未生成，这次导出不包含新移调。" : "") +
        (s.take.spans.reduce((n, [a, b]) => n + b - a, 0) < s.song.seconds * 0.8
          ? vocalOnly()
            ? "\n未录制的部分保留静音。"
            : "\n未录制的部分只保留伴奏。"
          : ""),
    );
  }
  text("confirm", words ? "保存歌词" : file ? "导入录音" : "下载 WAV");
  $("dialog").showModal();
  $("confirm").onclick = async () => {
    try {
      if (words) {
        s.song.lyrics = await api("/api/lyrics", {
          song: s.song.id,
          text: $("lrc").value,
        });
        s.song.lyricsDraft = false;
        const parked = !s.range?.custom && s.pos === s.practice[s.line].start;
        rebuildPractice();
        if (parked) s.pos = s.practice[s.line].start;
        else if (s.range?.custom)
          s.range = customRange(s.song, s.range.start, s.range.end, s.practice);
        selectLine(s.pos);
        text("lyricsStatus", "编辑歌词");
        listing();
        paint();
      } else if (file) {
        const data = $("file").files[0],
          start = $("start").valueAsNumber;
        if (!data || !$("start").validity.valid || !Number.isFinite(start))
          throw Error("请选择 WAV 并填写有效起点。");
        if (data.size > 130 * 1024 * 1024) throw Error("文件不能超过 130 MB。");
        $("dialog").close();
        await task("正在导入清唱…", () =>
          saveTake({ start, imported: true }, data),
        );
      } else {
        $("dialog").close();
        await task("正在混音并导出 WAV…", async () => {
          const res = await api(
            "/api/export",
            {
              song: s.song.id,
              id: s.take.id,
              kind,
              edits: s.edits,
              ...levels(),
            },
            {},
            true,
          );
          download(
            await res.blob(),
            s.song.title +
              "-" +
              (kind === "raw" ? "原声" : models[s.take.preset]) +
              "-" +
              s.take.id.slice(0, 5) +
              ".wav",
          );
        });
      }
      $("dialog").close();
    } catch (e) {
      text("dialogError", errorText(e));
    }
  };
}
function bindCuts() {
  const canvas = $("pitch");
  let drag;
  const fingers = new Map();
  let chartFrame;
  function repaintView() {
    // Never seek or restart the audio graph while browsing. During playback
    // the animation loop already redraws this viewport on the next frame.
    if (engine.active || chartFrame) return;
    chartFrame = requestAnimationFrame(() => {
      chartFrame = null;
      if (!engine.active) paint();
    });
  }
  function pan(dx) {
    if (!dx || s.record || s.busy || !s.chart?.scale) return;
    const next = panPitch(s.chart, s.panView, dx, s.song.seconds);
    if (next.left === (s.panView || s.chart).left) return;
    s.panView = next;
    repaintView();
  }
  $("pitchPane").addEventListener(
    "wheel",
    (e) => {
      const dx = horizontalScroll(e, canvas.clientWidth - 34);
      if (!dx) return;
      e.preventDefault();
      if (!drag && !fingers.size) pan(dx);
    },
    { passive: false },
  );
  $("backToPlayhead").onclick = () => {
    s.panView = null;
    repaintView();
  };
  const limit = () => Math.floor(s.song.seconds * 100 + 1e-8) / 100;
  function apply(range, view = fitCut(s.song, range)) {
    stop();
    // Keep the far-end handle visible when the start is off the left edge.
    s.panView = s.dragging && range.start < view.left ? view : null;
    s.range = range;
    s.cutView = range.manual ? null : view;
    s.pos = range.start;
    const changed = s.line !== range.first;
    s.line = range.first;
    if (s.filter || s.adjustedOnly) {
      s.filter = s.adjustedOnly = false;
      listing();
    } else if (changed) editor(true);
    else refreshRange();
    paint();
  }
  function clear() {
    stop();
    s.panView = null;
    s.range = null;
    s.cutView = null;
    refreshRange();
    paint();
  }
  $("clearCut").onclick = clear;
  $("cutRecord").onclick = () => record("line");
  $("customToggle").onclick = () => {
    if (s.range.custom) return clear();
    stop();
    const { start, end } = s.range;
    const range = customRange(
      s.song,
      start,
      Math.min(end, limit()),
      s.practice,
    );
    if (!range) return toast("请在音高图上拖选至少 0.25 秒。");
    apply(range);
    document.querySelector(".stage").scrollIntoView({ block: "nearest" });
  };
  for (const group of document.querySelectorAll(".cutPoint")) {
    const key = group.dataset.point;
    const input = group.querySelector("input");
    const [mark, minus, plus] = group.querySelectorAll("button");
    function set(value) {
      const bounds = { ...s.range, [key]: value };
      const range = s.segmentMode
        ? selectedSegment(
            bounds.start,
            bounds.manual && key === "start" ? null : bounds.end,
          )
        : customRange(s.song, bounds.start, bounds.end, s.practice);
      if (range) apply(range);
      else toast("请填入歌曲内的时间，起点和终点至少相隔 0.25 秒。");
      input.value = cutTime(s.range[key]);
    }
    mark.onclick = () =>
      set(engine.active ? clamp(engine.time, 0, limit()) : s.pos);
    minus.onclick = () => set(s.range[key] - 0.05);
    plus.onclick = () => set(s.range[key] + 0.05);
    input.onfocus = () => input.select();
    input.onchange = () => set(parseCutTime(input.value));
    input.onkeydown = (e) => {
      if (e.key === "Enter") input.blur();
      if (e.key === "Escape") {
        input.value = cutTime(s.range[key]);
        input.blur();
      }
      if (e.key === "ArrowUp" || e.key === "ArrowDown") {
        e.preventDefault();
        set(s.range[key] + (e.key === "ArrowUp" ? 0.01 : -0.01));
      }
    };
  }
  function edge(x, chart, range) {
    if (!range.custom) return null;
    const a = Math.abs(34 + (range.start - chart.left) * chart.scale - x);
    const b = Math.abs(34 + (range.end - chart.left) * chart.scale - x);
    return Math.min(a, b) <= 11 ? (a < b ? "start" : "end") : null;
  }
  const at = (x, chart) =>
    clamp(chart.left + (x - 34) / chart.scale, 0, limit());
  canvas.onpointerdown = (e) => {
    if (s.busy || s.record || e.button !== 0) return;
    if (e.pointerType !== "touch" && (!e.isPrimary || fingers.size)) return;
    canvas.setPointerCapture(e.pointerId);
    if (e.pointerType === "touch") {
      fingers.set(e.pointerId, e.clientX);
      if (fingers.size > 1) {
        // The second contact turns a pending single-finger edit into a pan.
        // Do not convert the last finger up into a click or selection.
        if (drag) finish(drag.id, null);
        return;
      }
    }
    if (!e.isPrimary) return;
    const chart = s.chart;
    const x = e.clientX - canvas.getBoundingClientRect().left;
    drag = {
      id: e.pointerId,
      x,
      chart,
      side: edge(x, chart, s.range),
      previous: s.range,
      pos: s.pos,
      line: s.line,
      view: s.cutView,
      panView: s.panView,
    };
  };
  canvas.onpointermove = (e) => {
    if (s.busy || s.record) return;
    if (fingers.has(e.pointerId)) {
      const prev = fingers.get(e.pointerId);
      fingers.set(e.pointerId, e.clientX);
      if (fingers.size === 2) pan((prev - e.clientX) / 2);
      if (fingers.size > 1 || !drag) return;
    }
    const x = e.clientX - canvas.getBoundingClientRect().left;
    if (!drag) {
      canvas.style.cursor = candidate(s.take)
        ? "pointer"
        : edge(x, s.chart, s.range)
          ? "ew-resize"
          : "crosshair";
      return;
    }
    if (e.pointerId !== drag.id || (!s.dragging && Math.abs(x - drag.x) < 4))
      return;
    if (candidate(s.take)) return;
    const { chart, side, previous } = drag;
    const a = at(drag.x, chart),
      b = at(x, chart);
    let start = Math.min(a, b),
      end = Math.max(a, b);
    if (side === "start") {
      end = previous.end;
      start = clamp(previous.start + b - a, 0, end - 0.25);
    } else if (side === "end") {
      start = previous.start;
      end = clamp(previous.end + b - a, start + 0.25, limit());
    } else if (s.dragging && end - start < 0.25) {
      // If the pointer reverses direction, keep the minimum span anchored
      // at the original press instead of leaving an old selection visible.
      start = clamp(b < a ? a - 0.25 : a, 0, limit() - 0.25);
      end = start + 0.25;
    }
    const range = s.segmentMode
      ? selectedSegment(
          side === "end" ? start : Math.round(start * 100) / 100,
          side === "start"
            ? previous.manual
              ? null
              : end
            : Math.round(end * 100) / 100,
        )
      : customRange(s.song, start, end, s.practice);
    if (!range) return;
    s.dragging = true;
    apply(range, chart);
  };
  function finish(id, releaseX) {
    if (!drag || id !== drag.id) return;
    const { previous, view, chart, x, pos, line, panView } = drag;
    const moved = s.dragging;
    drag = null;
    s.dragging = false;
    if (releaseX === null && moved) {
      s.range = previous;
      s.cutView = view;
      s.panView = panView;
      s.pos = pos;
      s.line = line;
      editor(true);
      paint();
    } else if (releaseX !== null && !moved) {
      const delta = Math.abs(
        releaseX - canvas.getBoundingClientRect().left - x,
      );
      if (delta >= 4) toast("补唱片段至少需要 0.25 秒。");
      else seek(at(x, chart));
    }
  }
  function release(e) {
    fingers.delete(e.pointerId);
    finish(e.pointerId, e.type === "pointerup" ? e.clientX : null);
  }
  canvas.onpointerup =
    canvas.onpointercancel =
    canvas.onlostpointercapture =
      release;
}
function bind() {
  $("key").onclick = () => {
    if (s.key) return key(-s.key, true);
    s.keyLocked = !s.keyLocked;
    controls();
    toast(s.keyLocked ? "已锁定原调。" : "已解锁手动移调。当前仍为原调。");
  };
  $("lower").onclick = () => key(-1);
  $("raise").onclick = () => key(1);
  $("songs").onchange = () => {
    stop();
    task("正在载入歌曲…", () => loadSong($("songs").value));
  };
  $("clips").onchange = () => {
    if ($("clips").value !== "") seek(Math.max(0, +$("clips").value));
    $("clips").value = "";
  };
  $("takes").onchange = () => {
    stop();
    s.range = null;
    if (!$("takes").value) {
      s.key = 0;
      s.keyLocked = true;
    }
    task("加载录音…", () => openTake($("takes").value));
  };
  $("home").onclick = () => seek(0);
  $("play").onclick = () => (engine.active ? stop() : play());
  $("record").onclick = () => record("all");
  $("punch").onclick = () => record("line");
  $("cancelJob").onclick = cancelJob;
  $("cancelPunch").onclick = () => abandonPunch(false);
  $("restartPunch").onclick = () => abandonPunch(true);
  $("punchEnd").onchange = () => {
    const last = Number($("punchEnd").value);
    stop();
    s.panView = null;
    s.range = { first: s.line, last };
    if (last > s.line && (s.filter || s.adjustedOnly)) {
      s.filter = s.adjustedOnly = false;
      listing();
    }
    refreshRange();
    paint();
  };
  $("from").onclick = () => record("here");
  $("from").title = "从当前播放位置新录一条，保留之前的版本";
  $("generate").onclick = async () => {
    stop();
    await task("正在准备变声…", generate);
    if (candidate(s.take)?.status === "preview") listenSegment(0.35);
  };
  const audition = (kind, margin = 0) => {
    const { start, end, manual } = s.range;
    const until = manual ? suggestedEnd(start, s.song, s.practice) : end;
    play(
      kind,
      Math.max(0, start - margin),
      Math.min(s.song.seconds, until + margin),
      true,
      false,
      s.range,
    );
  };
  $("listen").onclick = () => audition("vocal");
  const ownTrack = () =>
    s.take.preset && s.source !== "raw" ? "voice" : "raw";
  $("audition").onclick = () => audition(ownTrack());
  $("joinPreview").onclick = () => audition(ownTrack(), 1);
  $("follow").onchange = () => {
    s.follow = $("follow").checked;
    paint(engine.active ? engine.time : s.pos);
  };
  $("review").onclick = () => {
    stop();
    s.panView = null;
    s.range = null;
    s.adjustedOnly = false;
    s.filter = !s.filter;
    if (s.filter) {
      s.line = s.score.lines.findIndex((r) => r.status === "review");
      s.pos = s.practice[s.line].start;
    }
    listing();
    controls();
    paint();
  };
  bindTuning();
  $("close").onclick = () => $("dialog").close();
  for (const id of ["import", "export", "lyrics"])
    $(id).onclick = () => dialog(id);
  $("lrcFile").onchange = async () => {
    const file = $("lrcFile").files[0];
    if (file) $("lrc").value = await file.text();
  };
  for (const b of document.querySelectorAll("[data-source]"))
    b.onclick = () => {
      const active = engine.active;
      stop();
      s.source = b.dataset.source;
      controls();
      if (active) play();
    };
  $("reset").onclick = () => {
    $("match").checked = true;
    for (const k of mixSliders) {
      $(k).value =
        k === "guide" && vocalOnly() ? vocalGuideDb : $(k).defaultValue;
      $(k).oninput();
    }
    if (engine.active) play(s.source, engine.time);
  };
  for (const slider of document.querySelectorAll("input[type=range]")) {
    valueLabel(slider);
    const id = slider.id;
    slider.oninput = () => {
      valueLabel(slider);
      if (id === "shift" || id === "gain") {
        const i = s.line,
          shift = +$("shift").value,
          gain = +$("gain").value;
        s.edits = s.edits.filter((e) => e.i !== i);
        if (shift || gain) s.edits.push({ i, shift, gain });
        sessionStorage.setItem("draft-" + s.take.id, JSON.stringify(s.edits));
        if (id === "gain") engine.automate(fullEdits());
        tuningBadges();
        if (!engine.active) paint();
        if (s.adjustedOnly && !shift) {
          s.adjustedOnly = false;
          listing();
        }
      } else engine.volume(id, levels(s.source)[id]);
    };
  }
  $("match").onchange = () => engine.volume("voice", levels(s.source).voice);
  $("offset").onchange = () => {
    if (engine.active && !s.record) play(s.source, engine.time);
  };
  bindCuts();
  bindSegments();
  const bar = $("wave");
  bar.onpointerdown = (e) => {
    if (!s.record && !s.busy) bar.setPointerCapture(e.pointerId);
  };
  bar.onpointermove = (e) => {
    if (bar.hasPointerCapture(e.pointerId))
      timeline(s, clamp(e.offsetX / bar.clientWidth, 0, 1) * s.song.seconds);
  };
  bar.onpointerup = (e) => {
    if (bar.hasPointerCapture(e.pointerId))
      seek((e.offsetX / bar.clientWidth) * s.song.seconds);
  };
  bar.onkeydown = (e) => {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      seek(
        (engine.active ? engine.time : s.pos) +
          (e.key === "ArrowLeft" ? -3 : 3),
      );
    }
  };
  window.addEventListener("resize", () =>
    paint(engine.active ? engine.time : s.pos),
  );
  window.addEventListener("beforeunload", (e) => {
    if (s.record || s.pending) {
      e.preventDefault();
      e.returnValue = "";
    }
  });
  document.onkeydown = (e) => {
    if (
      $("dialog").open ||
      $("punchReview").open ||
      $("tuner").open ||
      s.busy ||
      e.target.closest("select,input,textarea,button")
    )
      return;
    if (e.code === "Space") {
      e.preventDefault();
      if (s.record) engine.halt();
      else $("play").click();
    }
  };
}
async function init() {
  try {
    if (ticket) {
      token = (await api("/api/enter", ticket)).token;
      sessionStorage.setItem("access", token);
    }
    if (!token) throw Error("录音室仅限本机访问。");
    const [songs, config] = await Promise.all([
      api("/api/songs"),
      api("/api/models").catch(() => ({
        presets: [],
        message: "暂时无法读取本机模型。请在保存录音后刷新页面重试。",
      })),
    ]);
    modelMenu(config);
    if (!songs.length) {
      $("locked").hidden = $("import").hidden = $("export").hidden = true;
      $("firstRun").hidden = false;
      $("reloadSongs").onclick = () => location.reload();
      return;
    }
    songMenu(songs);
    engine = new Engine(audioFetch);
    const job = await api("/api/job");
    const first = running(job) ? job.song : sessionStorage.getItem("song");
    const id = songs.find((t) => t.id === first)?.id || songs[0].id;
    document.querySelector("main").hidden = false;
    $("locked").hidden = true;
    document.querySelector("main").inert = true;
    bind();
    await loadSong(id);
    document.querySelector("main").inert = false;
    controls();
    if (running(job)) await poll(job);
    s.busy = false;
    controls();
    paint();
    status();
  } catch (e) {
    document.querySelector("main").hidden = true;
    $("locked").hidden = false;
    text("locked", errorText(e) + "　请双击「打开翻唱录音室.command」。");
    console.error(e);
  }
}
init();

function shiftAt(edits, index) {
  return edits?.find((e) => e.i === index)?.shift || 0;
}
function shiftLabel(index) {
  const d = shiftAt(s.edits, index);
  const applied = s.take?.preset ? shiftAt(s.take.edits, index) : 0;
  return (d !== applied ? "待 " : "") + (d || applied ? sign(d) : "");
}
function previewShifts(edits) {
  s.preview = null;
  if (!s.score || !edits?.some((e) => e.shift)) return;
  const track = new Float32Array(s.score.hz.length);
  for (const e of edits) {
    if (!e.shift) continue;
    const line = s.song.lines[e.i],
      gain = 2 ** (e.shift / 12);
    for (
      let j = Math.round(line.start * 100);
      j < Math.round(line.end * 100);
      j++
    )
      track[j] = s.score.hz[j] * gain;
  }
  s.preview = track;
}
function tuningBadges() {
  if (!engine.active) previewShifts(s.edits);
  const count = s.edits.filter((e) => e.shift).length;
  text(
    "tunedCount",
    count
      ? count + " 句" + (pending() ? " · 待生成" : " · 已调")
      : "可独立设置",
  );
  $("onlyTuned").disabled = s.busy || !!s.record || !count;
  if (!s.job) text("modelStatus", modelStatus());
  for (const el of $("list").querySelectorAll("button[data-i] em"))
    el.textContent = shiftLabel(+el.parentNode.dataset.i);
}
function bindTuning() {
  $("showShift").onchange = () => paint(engine.active ? engine.time : s.pos);
  const modal = $("tuner");
  let fields = [];
  const suggestion = (i) => s.advice[i]?.shift ?? null;
  const fillable = () =>
    suggestedEdits(
      s.advice,
      fields.map((f) => f.valueAsNumber),
    );
  const tell = () => {
    const invalid = fields.some(
      (f) => !f.validity.valid || !Number.isFinite(f.valueAsNumber),
    );
    const count = fields.filter((f) => +f.value !== 0).length;
    const available = fillable().length;
    $("suggestAll").disabled = invalid || !available;
    $("keepTuning").disabled = invalid;
    text(
      "suggestAll",
      available ? "填入 " + available + " 句建议" : "填入建议",
    );
    text(
      "tuneMessage",
      invalid
        ? "请填 −12 至 +12，步进 0.1。"
        : count +
          (s.available.size
            ? " 句移调 · 生成新版本后生效"
            : " 句移调 · 配置模型后可生成"),
    );
  };
  $("tune").onclick = () => {
    stop();
    const count = s.advice.filter((r) => r.shift !== null).length;
    text("tuneSong", s.song.title + " · " + keyName(s.key));
    text(
      "tuneIntro",
      (vocalOnly() ? "只移我的人声，原唱不动。" : "只移人声，伴奏不动。") +
        "负数降调，正数升调。连音建议会一起填入两句，批量填入保留已有的非零设置。",
    );
    const pane = $("tuneRows");
    pane.replaceChildren();
    fields = s.practice.map((r, i) => {
      const row = document.createElement("div");
      row.className = "phraseGrid";
      row.dataset.i = i;
      row.innerHTML =
        '<div class="tuneLine"><small></small><span></span></div><span class="advice"></span><div class="amount"><input type="number" step="0.1" min="-12" max="12" required><button class="plain">归零</button></div>';
      row.querySelector("small").textContent =
        "第 " + (i + 1) + " 句 · " + time(r.start);
      row.querySelector(".tuneLine span").textContent = labelAt(i);
      const field = row.querySelector("input"),
        reason = row.querySelector(".advice");
      field.setAttribute("aria-label", "第 " + (i + 1) + " 句移调半音");
      field.value = shiftAt(s.edits, i);
      field.oninput = tell;
      const reset = row.querySelector("button");
      reset.setAttribute("aria-label", "第 " + (i + 1) + " 句归零");
      reset.onclick = () => {
        field.value = 0;
        tell();
      };
      const target = suggestion(i);
      if (target !== null) {
        const { pair, reason: why } = s.advice[i];
        const accept = document.createElement("button");
        accept.textContent = sign(target.toFixed(1));
        accept.className = "soft";
        const label =
          pair == null
            ? "第 " + (i + 1) + " 句"
            : "第 " +
              (Math.min(i, pair) + 1) +
              "、" +
              (Math.max(i, pair) + 1) +
              " 句";
        accept.title =
          why + " · 将" + label + "人声移调设为 " + sign(target) + " 半音";
        accept.setAttribute("aria-label", accept.title);
        accept.onclick = () => {
          if (pair != null) {
            const other = fields[pair];
            if (other.valueAsNumber !== 0 && other.valueAsNumber !== target) {
              text(
                "tuneMessage",
                "第 " + (pair + 1) + " 句有其他设置，已保留。可手动改值。",
              );
              return;
            }
            other.value = target;
          }
          field.value = target;
          tell();
        };
        reason.append(accept);
        if (pair != null) {
          const note = document.createElement("small");
          note.textContent = "与第 " + (pair + 1) + " 句连调";
          reason.append(note);
        }
      } else reason.textContent = s.advice[i]?.reason || "手动调整";
      pane.append(row);
      return field;
    });
    $("recommended").checked = false;
    $("recommended").disabled = !count;
    tell();
    modal.showModal();
    pane.scrollTop = 0;
  };
  $("recommended").onchange = () => {
    Array.from($("tuneRows").children).forEach(
      (e, i) => (e.hidden = $("recommended").checked && suggestion(i) === null),
    );
    $("tuneRows").scrollTop = 0;
  };
  $("suggestAll").onclick = () => {
    for (const { i, shift } of fillable()) fields[i].value = shift;
    tell();
  };
  $("restoreTuning").onclick = () => {
    fields.forEach((f, i) => (f.value = shiftAt(s.take.edits, i)));
    tell();
  };
  $("cancelTuning").onclick = () => modal.close();
  $("keepTuning").onclick = () => {
    const newEdits = fields
      .map((f, i) => ({
        i,
        gain: s.edits.find((e) => e.i === i)?.gain || 0,
        shift: f.valueAsNumber,
      }))
      .filter((e) => e.gain || e.shift);
    s.edits = newEdits;
    sessionStorage.setItem("draft-" + s.take.id, JSON.stringify(s.edits));
    modal.close();
    listing();
    controls();
    paint();
    if (pending() && !s.available.size)
      toast("已保存移调草稿，配置变声模型后可生成试听。");
    else if (pending())
      toast(
        "已更新移调草稿。点「" +
          $("generate").lastElementChild.textContent +
          "」试听。",
      );
  };
  $("onlyTuned").onclick = () => {
    stop();
    s.panView = null;
    s.range = null;
    s.filter = false;
    s.adjustedOnly = !s.adjustedOnly;
    if (s.adjustedOnly && !shiftAt(s.edits, s.line)) {
      s.line = s.song.lines.findIndex((r, i) => shiftAt(s.edits, i));
      s.pos = s.practice[s.line].start;
    }
    listing();
    controls();
    paint();
  };
  for (const id of ["before", "after"])
    $(id).onclick = () => {
      const row = s.practice[s.line];
      play("voice", row.start, row.end, true, id === "before");
    };
}
