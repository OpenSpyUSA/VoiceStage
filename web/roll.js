const get = (id) => document.getElementById(id);
export const clamp = (n, a, b) => Math.max(a, Math.min(b, n));
// Wheel deltas are in CSS pixels on trackpads. Preserve vertical page scroll
// and browser zoom, including the Ctrl+wheel events from a pinch.
export function horizontalScroll(event, width) {
  if (event.ctrlKey || event.metaKey) return 0;
  const { deltaMode, deltaX, deltaY, shiftKey } = event;
  const dx =
    shiftKey && !deltaX
      ? deltaY
      : Math.abs(deltaX) > Math.abs(deltaY)
        ? deltaX
        : 0;
  return dx * (deltaMode === 1 ? 16 : deltaMode === 2 ? width : 1);
}
export function panPitch(chart, view, dx, seconds) {
  const { left, duration } = view || chart;
  // Follow mode may already show a little space before or after the song.
  // Preserve that margin on reversal without letting the user drift past it.
  const min = view?.min ?? Math.min(0, left);
  const max = view?.max ?? Math.max(seconds - duration, left);
  return { left: clamp(left + dx / chart.scale, min, max), duration, min, max };
}
export function time(t) {
  const num = Math.max(0, Math.floor(t));
  return [Math.floor(num / 60), num % 60]
    .map((n) => String(n).padStart(2, "0"))
    .join(":");
}
export function cutTime(t) {
  const ticks = Math.round(t * 100);
  return (
    time(Math.floor(ticks / 100)) + "." + String(ticks % 100).padStart(2, "0")
  );
}
export function parseCutTime(input) {
  const value = input.trim().replace("：", ":").replace(",", ".");
  if (/^\d+(?:\.\d{1,2})?$/.test(value)) return Number(value);
  const m = /^(\d+):([0-5]?\d(?:\.\d{1,2})?)$/.exec(value);
  return m ? Number(m[1]) * 60 + Number(m[2]) : NaN;
}
// Use centiseconds for the minimum length. For example, 0.57 - 0.32 is
// slightly less than a quarter second in floating point.
export function customRange(song, start, end, lines = song.lines) {
  const a = Math.round(start * 100),
    b = Math.round(end * 100);
  if (
    !Number.isFinite(a + b) ||
    a < 0 ||
    b - a < 25 ||
    b > Math.floor(song.seconds * 100 + 1e-8)
  )
    return null;
  const next = lines.findIndex((row) => row.end > a / 100);
  const first = next < 0 ? lines.length - 1 : next;
  const last = Math.max(
    first,
    lines.findLastIndex((row) => row.start < b / 100),
  );
  return { first, last, start: a / 100, end: b / 100, custom: true };
}
export function fitCut(song, range) {
  const length = range.end - range.start;
  const duration = Math.min(song.seconds, Math.max(4, length + 2));
  return {
    left: clamp(
      (range.start + range.end - duration) / 2,
      0,
      song.seconds - duration,
    ),
    duration,
  };
}
const midi = (hz) => 69 + 12 * Math.log2(hz / 440);
const name = (n) =>
  ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"][n % 12] +
  (Math.floor(n / 12) - 1);
// Use the first stable note at the new entrance, as in stage.score._entry.
function entryNote(hz, start, end) {
  const notes = hz
    .slice(Math.round(start * 100), Math.round(end * 100))
    .map((h) => (h > 0 ? midi(h) : 0));
  const first = notes.findIndex((n) => n > 0);
  if (first < 0) return "";
  let attack = notes.filter((n) => n > 0).slice(0, 15);
  for (let i = first; i < Math.min(notes.length - 10, first + 45); i += 3) {
    const w = notes.slice(i, i + 11);
    if (Math.min(...w) > 0 && Math.max(...w) - Math.min(...w) < 1) {
      attack = w;
      break;
    }
  }
  attack.sort((a, b) => a - b);
  return name(Math.round(attack[Math.floor(attack.length / 2)]));
}
// Keep the score and saved edits on their original indices. Breath-based
// boundaries can split a sustained lyric well before the next line starts.
export function practiceRows({ lines, lyrics, hz }) {
  const rows = lines.map((line) => ({ ...line, cues: [] }));
  lyrics.forEach(([t], j) => {
    // A cue just ahead of a boundary belongs to the upcoming entrance.
    const row =
      rows.findLast((r) => r.start <= t + 0.26 && t < r.end) ??
      rows.find((r) => t < r.start && r.start - t <= 1);
    if (row) row.cues.push(j);
  });
  rows.forEach((row, i) => {
    const at = lyrics[row.cues[0]]?.[0];
    if (at != null && at - row.start > 0.5 && row.end - at >= 0.25) {
      // Keep a short lead-in for an already voiced onset.
      const frame = Math.round(at * 100);
      const sounding = hz.slice(frame, frame + 6).some((h) => h > 0);
      const start = Math.round((at - (sounding ? 0.1 : 0)) * 100) / 100;
      const previous = rows[i - 1];
      if (previous && row.start - previous.end <= 0.3) previous.end = start;
      row.start = start;
      row.refNote = entryNote(hz, start, row.end);
    }
    const prev = lyrics.findLastIndex(([t]) => t < row.start);
    row.continuation = prev >= 0 && row.start - lyrics[prev][0] < 5 ? prev : -1;
    row.label = row.cues.length
      ? row.cues.map((j) => lyrics[j][1]).join(" ")
      : row.continuation >= 0
        ? lyrics[row.continuation][1] + "（续）"
        : "第 " + (i + 1) + " 句";
  });
  return rows;
}
export function lyricPair(row, lyrics, pos) {
  if (row.cues.length) {
    const j =
      row.cues.findLast((index) => lyrics[index][0] <= pos + 0.03) ??
      row.cues[0];
    return [lyrics[j][1], lyrics[j + 1]?.[1] || ""];
  }
  const next = lyrics.find(([t]) => t > row.start);
  return [
    row.continuation >= 0 ? lyrics[row.continuation][1] : row.label,
    next?.[1] || "",
  ];
}
function space(elem) {
  const w = elem.clientWidth,
    h = elem.clientHeight,
    r = window.devicePixelRatio || 1;
  if (elem.width !== Math.round(w * r) || elem.height !== Math.round(h * r)) {
    elem.width = Math.round(w * r);
    elem.height = Math.round(h * r);
  }
  const c = elem.getContext("2d");
  c.setTransform(r, 0, 0, r, 0, 0);
  c.clearRect(0, 0, w, h);
  return { c, w, h };
}
export function peaks(buffer) {
  const data = buffer.getChannelData(0),
    n = 1600,
    step = Math.floor(data.length / n);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let p = 0;
    for (let j = i * step; j < (i + 1) * step; j += 6)
      p = Math.max(p, Math.abs(data[j]));
    out[i] = Math.sqrt(p);
  }
  return out;
}
const mint = "#aaf0d5",
  warm = "#ffb278";
export function timeline(s, pos) {
  const wave = get("wave"),
    { c, w, h } = space(wave);
  const scale = w / s.song.seconds,
    x = pos * scale;
  for (const [a, b] of s.take?.spans || []) {
    c.fillStyle = "#d8a181";
    c.fillRect(a * scale, h - 3, Math.max(2, (b - a) * scale), 2);
  }
  if (s.segmentMode) {
    c.fillStyle = mint;
    for (const [a, b] of s.take?.parts || []) {
      c.fillRect(a * scale, h - 4, Math.max(1, (b - a) * scale - 1), 3);
    }
  }
  const range = s.record?.punch || s.range;
  const { start, end } = range || s.practice[s.line];
  const right = range?.manual ? (s.record ? Math.max(pos, start) : start) : end;
  c.fillStyle = range?.custom ? "#9bffdc4b" : "#9bffdc2b";
  c.fillRect(start * scale, 0, Math.max(2, (right - start) * scale), h);
  for (let i = 0; i < w; i += 3.2) {
    const val = s.peaks?.[Math.floor((i / w) * s.peaks.length)] || 0;
    const size = Math.min(h - 9, Math.max(2, val * (h - 10)));
    c.fillStyle = i < x ? mint : "#5a6871";
    c.fillRect(i, (h - size) / 2, 2.1, size);
  }
  c.fillStyle = "#fff";
  c.fillRect(x - 1, 0, 2, h);
  if (range?.custom) {
    c.fillStyle = mint;
    for (const t of [start, right]) c.fillRect(t * scale - 1, 0, 2, h);
  }
  if (s.panView) {
    c.fillStyle = mint;
    c.fillRect(s.panView.left * scale, 0, s.panView.duration * scale, 2);
  }
  wave.setAttribute("aria-valuenow", Math.round(pos));
  wave.setAttribute("aria-valuetext", time(pos));
  get("clock").textContent = time(pos);
}
export function roll(s, pos) {
  const { c, w, h } = space(get("pitch"));
  const cut = s.range?.custom ? s.range : null;
  const view = s.panView || (cut && s.cutView);
  get("backToPlayhead").hidden = !s.panView;
  const fixed =
    view &&
    !s.record &&
    (s.panView ||
      s.dragging ||
      (pos >= view.left && pos <= view.left + view.duration));
  const duration = fixed ? view.duration : clamp(w / 83, 6, 12),
    scale = (w - 34) / duration;
  const left = fixed ? view.left : pos - duration * 0.28;
  s.chart = { left, scale, duration };
  const x = (t) => 34 + (t - left) * scale;
  const cursor = x(pos);
  const delta =
    s.follow && s.score?.matched && !s.record ? s.score.shift : s.key;
  const arr = s.song.hz,
    raw = s.record ? s.live : s.score?.hz;
  const target = arr[Math.max(0, Math.round(pos * 100))],
    vocal = raw?.[Math.round(pos * 100)];
  const keys = s.bounds;
  const lo = keys[0] + Math.min(delta, s.score?.shift || delta),
    hi = keys[1] + Math.max(delta, s.score?.shift || delta);
  const y = (n) => h - 7 - ((n - lo) * (h - 14)) / (hi - lo);
  const from = Math.max(0, Math.floor(left * 100)),
    to = Math.min(arr.length, Math.ceil((left + duration) * 100));
  get("ref").textContent = target
    ? name(Math.round(midi(target) + delta))
    : "—";
  get("mine").textContent = vocal ? name(Math.round(midi(vocal))) : "—";
  get("refLabel").textContent = delta === s.key ? "目标音高" : "随调参考";
  c.lineWidth = 1;
  c.font = "12px ui-monospace,monospace";
  c.textBaseline = "middle";
  for (let n = Math.ceil(lo); n <= hi; n++) {
    if (![0, 4, 7].includes(n % 12)) continue;
    const v = Math.round(y(n));
    c.fillStyle = "#909faa";
    c.fillText(name(n), 0, v);
    c.fillStyle = n % 12 ? "#ffffff0e" : "#ffffff1b";
    c.fillRect(34, v, w - 34, 1);
  }
  c.save();
  c.beginPath();
  c.rect(34, 0, w - 34, h);
  c.clip();
  const step = Math.max(1, Math.ceil(52 / scale));
  for (
    let i = Math.max(0, Math.ceil(left / step) * step);
    i < left + duration;
    i += step
  ) {
    c.fillStyle = "#ffffff0b";
    c.fillRect(x(i), 0, 1, h);
    if ((cut || s.panView) && i <= s.song.seconds && x(i) + 42 <= w) {
      c.fillStyle = "#95a5b2";
      c.fillText(time(i), x(i) + 3, h - 9);
    }
  }
  if (cut) {
    c.fillStyle = "#aaf0d523";
    const end = cut.manual
      ? s.record
        ? Math.max(pos, cut.start)
        : cut.start
      : cut.end;
    c.fillRect(x(cut.start), 0, x(end) - x(cut.start), h);
  }
  if (!s.record)
    for (const line of s.score?.lines || [])
      for (const item of line.issues) {
        c.fillStyle = "#ff9c7930";
        c.fillRect(x(item.start), 0, scale * (item.end - item.start), h);
      }
  c.fillStyle = "#05080e2b";
  c.fillRect(34, 0, Math.max(0, cursor - 34), h);
  const draw = (hz, off, color, stroke) => {
    if (!hz) return;
    c.beginPath();
    let prev = null;
    for (let i = from; i < to; i++) {
      if (!hz[i]) {
        prev = null;
        continue;
      }
      const note = midi(hz[i]) + off;
      if (prev === null || Math.abs(note - prev) > 4)
        c.moveTo(x(i / 100), y(note));
      else c.lineTo(x(i / 100), y(note));
      prev = note;
    }
    c.lineWidth = stroke;
    c.lineCap = "round";
    c.lineJoin = "round";
    c.strokeStyle = color;
    c.stroke();
  };
  draw(arr, delta, "#aaf0d51c", 10);
  draw(arr, delta, mint, 3);
  draw(raw, 0, warm, 2.5);
  // A visual estimate, independent of the measured microphone and reference.
  const preview = !s.record && !s.follow && s.preview;
  get("shiftLegend").hidden = !preview;
  if (preview && get("showShift").checked) {
    c.setLineDash([4, 4]);
    draw(preview, 0, "#ded4ff", 2);
    c.setLineDash([]);
  }
  c.fillStyle = "#ffffffaa";
  c.fillRect(cursor - 1, 0, 1.5, h);
  c.beginPath();
  c.moveTo(cursor - 4, 0);
  c.lineTo(cursor + 4, 0);
  c.lineTo(cursor, 5);
  c.fill();
  if (vocal || target) {
    c.beginPath();
    c.arc(
      cursor,
      y(vocal ? midi(vocal) : midi(target) + delta),
      5.5,
      0,
      Math.PI * 2,
    );
    c.fillStyle = vocal ? warm : mint;
    c.fill();
    c.strokeStyle = "#16312c";
    c.lineWidth = 1.5;
    c.stroke();
  }
  if (cut) {
    c.fillStyle = mint;
    for (const [sec, side] of [
      [cut.start, 1],
      [cut.end, -1],
    ]) {
      if (cut.manual && side < 0) continue;
      const edge = x(sec);
      c.fillRect(edge - (side < 0 ? 2 : 0), 0, 2, h);
      if (s.record || (s.segmentMode && s.take?.segment?.status === "preview"))
        continue;
      c.fillRect(edge, 0, side * 9, 3);
      c.fillRect(edge, h - 3, side * 9, 3);
      c.beginPath();
      c.roundRect(edge + (side < 0 ? -4 : 4) - 5, h / 2 - 14, 10, 28, 4);
      c.fill();
      c.fillStyle = "#23443e";
      c.fillRect(edge + side * 4 - 1, h / 2 - 7, 2, 14);
      c.fillStyle = mint;
    }
  }
  c.restore();
}

// Pitch advice is relative to the actual backing key, independent of the
// optional transposed reference overlay. Lag is for estimation only.
export function phraseAdvice(song, score, key) {
  if (!score) return [];
  const notes = (hz) => hz.map((f) => (f > 0 ? midi(f) : 0));
  const ref = notes(song.hz),
    mic = notes(score.hz);
  function quantile(sorted, q) {
    const j = (sorted.length - 1) * q,
      i = Math.floor(j);
    return sorted[i] + (sorted[Math.ceil(j)] - sorted[i]) * (j - i);
  }
  const median = (values) =>
    quantile(
      values.sort((a, b) => a - b),
      0.5,
    );
  function stable(track) {
    return track.map((v, i) => {
      if (!v) return false;
      const l = track[i - 4],
        r = track[i + 4];
      return (
        !!l &&
        !!r &&
        Math.abs(l - r) < 1.45 &&
        Math.abs(v - 0.5 * (l + r)) < 0.8
      );
    });
  }
  const goodRef = stable(ref),
    goodMic = stable(mic);
  function held(t) {
    let before = 0,
      after = 0;
    for (let k = 0; k < 9; k++) {
      if (mic[t - k - 1]) before++;
      if (mic[t + k]) after++;
    }
    return before >= 5 && after >= 5;
  }
  const fail = (reason) => ({ reason, shift: null });
  const better = (diff, correction) =>
    diff.filter((x) => Math.abs(x - correction) < Math.abs(x)).length /
    diff.length;

  // A second check stays on the accompaniment clock. A good fit on one
  // sustained vowel must not outweigh a conflicting start or end.
  function onClock(left, right, correction, minShare) {
    const diff = [];
    for (let i = left; i < right; i++) {
      if (mic[i] && ref[i]) diff.push(mic[i] - ref[i] - key);
    }
    if (diff.length < 90 || better(diff, correction) < 0.85) return false;
    for (let n = 0; n < 3; n++) {
      const section = diff.slice(
        (n * diff.length) / 3,
        ((n + 1) * diff.length) / 3,
      );
      if (better(section, correction) < minShare) return false;
    }
    return median(diff.map((x) => Math.abs(x - correction))) <= 0.9;
  }

  const rows = song.lines.map(({ start, end }, index) => {
    const left = Math.round(start * 100),
      right = Math.round(end * 100);
    const grade = score.lines[index];
    if (!grade || grade.status === "empty") return fail("未唱");
    if (!score.matched) return fail("对齐不稳");
    const nRef = ref.slice(left, right).filter(Boolean).length;
    const nMic = mic.slice(left, right).filter(Boolean).length;
    if (Math.min(nRef, nMic) < 45) return fail("有效音太短");
    // Limit how far a candidate lag can slide to match other notes. Prefer
    // strong voice overlap and consistent errors throughout the phrase.
    let best = null;
    const candidates = [];
    for (let lag = -30; lag <= 30; lag += 2) {
      const diff = [];
      let count = 0;
      for (let i = left; i < right; i++) {
        const j = i - lag;
        if (j < left || j >= right || !mic[i] || !ref[j]) continue;
        count++;
        if (goodRef[j] && goodMic[i]) diff.push(mic[i] - ref[j] - key);
      }
      if (diff.length < 36 || count < 0.52 * Math.max(nRef, nMic)) continue;
      const center = median(diff);
      const cost =
        diff.reduce((a, b) => a + Math.min(2.8, Math.abs(b - center)), 0) /
          diff.length +
        1.6 * (1 - count / Math.max(nRef, nMic)) +
        0.003 * Math.abs(lag);
      candidates.push({ cost, center });
      if (!best || cost < best.cost) best = { cost, lag, diff, center, count };
    }
    if (!best) return fail("重叠不足");
    const { center, diff, lag, count } = best;
    const uncertain =
      Math.abs(lag) >= 28 || Math.abs(lag - 100 * grade.lag) > 22;
    if (diff.length < 0.42 * count) return fail("对齐不稳");
    if (diff.filter((x) => Math.abs(x) > 8).length > 0.14 * diff.length)
      return fail("请核对八度");
    const size = Math.abs(center);
    if (size > 5) return fail("偏差较大");
    if (size < 0.3) return fail("接近原调");
    const spread = quantile(diff, 0.8) - quantile(diff, 0.2);
    const within =
      diff.filter((x) => Math.abs(x - center) <= 0.95).length / diff.length;
    const tight = spread <= 1.4 && within >= 0.75;
    const from = held(left),
      to = held(right);
    if (!uncertain && size <= 3.5 && tight && !from && !to) {
      if (better(diff, center) < 0.72) return fail("偏差方向不一");
      return { shift: -Math.round(center * 10) / 10, reason: "整句较一致" };
    }

    // A larger move needs consistent pitch evidence at several plausible
    // offsets, plus an independent improvement on the original clock.
    const near = candidates
      .filter((c) => c.cost <= best.cost + 0.12)
      .map((c) => c.center);
    const range = Math.max(...near) - Math.min(...near);
    const correction = Math.sign(center) * Math.round(size);
    const skip =
      from || to ? "跨句连音" : uncertain ? "对齐不稳" : "句内起伏不一";
    if (
      size < 2 ||
      count < 0.7 * Math.max(nRef, nMic) ||
      diff.length < Math.max(75, 0.45 * count) ||
      near.length < 3 ||
      range > 0.8 ||
      spread > 1.65 ||
      within < 0.65 ||
      (uncertain && (!tight || range > 0.45 || Math.abs(lag) >= 28)) ||
      better(diff, correction) < 0.9 ||
      !onClock(left, right, correction, tight ? 0.6 : 0.7)
    )
      return fail(skip);
    return {
      shift: -correction,
      reason: "分段核对",
      uncertain,
      from,
      to,
      left,
      right,
    };
  });

  // Only an independently supported neighbour can resolve disputed timing.
  // For a held boundary, require contiguous edit ranges and safe outer edges.
  function partner(a, b) {
    if (!a?.shift || !b?.shift || a.shift !== b.shift) return false;
    if (a.right === undefined || b.left === undefined) return false;
    if (a.from || b.to || (a.uncertain && b.uncertain)) return false;
    if (a.to || b.from) {
      // Reject an isolated voiced blip on a breath or an uncovered gap.
      return (
        a.to &&
        b.from &&
        a.right === b.left &&
        mic.slice(a.right - 25, a.right + 25).filter(Boolean).length >= 45
      );
    }
    return b.left - a.right <= 50;
  }
  return rows.map((row, i) => {
    if (row.left === undefined) return row;
    const { shift, from, to, uncertain, reason } = row;
    const before = partner(rows[i - 1], row);
    const after = partner(row, rows[i + 1]);
    if (from || to) {
      if ((from && to) || (from && !before) || (to && !after))
        return fail("跨句连音");
      return { shift, reason: "连音同调", pair: from ? i - 1 : i + 1 };
    }
    if (uncertain && !before && !after) return fail("对齐不稳");
    return { shift, reason: before || after ? "相邻印证" : reason };
  });
}

// A paired recommendation is only safe to fill if neither half conflicts
// with a previously chosen amount. Independent manual edits remain possible.
export function suggestedEdits(advice, amounts) {
  return advice.flatMap(({ shift, pair }, i) => {
    if (shift == null || amounts[i] !== 0) return [];
    if (pair != null && amounts[pair] !== 0 && amounts[pair] !== shift)
      return [];
    return [{ i, shift }];
  });
}
