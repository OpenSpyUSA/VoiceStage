// Segment boundaries returned by the recorder are sample positions in seconds.
// Only round for display. Rounding each hand-off would leave tiny gaps.
export function segmentRange(song, lines, start, end = null) {
  const manual = end == null;
  end ??= song.seconds;
  if (
    !Number.isFinite(start) ||
    !Number.isFinite(end) ||
    start < 0 ||
    end > song.seconds + 1e-8 ||
    end - start < 0.25 - 1e-8
  )
    return null;
  const first = lines.findIndex((row) => row.end > start);
  const i = first < 0 ? lines.length - 1 : first;
  const last = manual
    ? i
    : Math.max(
        i,
        lines.findLastIndex((row) => row.start < end),
      );
  return { first: i, last, start, end, manual, custom: true };
}

export function suggestedEnd(start, song, lines) {
  return lines.find((line) => line.end >= start + 0.25)?.end ?? song.seconds;
}

export function candidate(take) {
  const part = take?.segment;
  return part?.status === "raw" || part?.status === "preview" ? part : null;
}

export function defaultVersion(takes) {
  return takes.find((take) => take.key === 0 && !candidate(take))?.id;
}
