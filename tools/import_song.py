"""将同一时间轴上的原曲、伴奏和独唱导唱导入本地曲库。"""

import argparse
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stage import library, score


def _write_track(path, target, label, channels, frames=None):
    """以伴奏为准，只允许在轨道末端补齐或裁掉最多 10 毫秒。"""
    rate = library.RATE
    if not path.is_file():
        raise ValueError(f"找不到{label}文件 {path}")
    with sf.SoundFile(path) as source:
        if (
            source.format not in ("WAV", "WAVEX")
            or source.channels not in (1, 2)
            or not 8000 <= source.samplerate <= 192000
            or not 0.25 <= source.frames / source.samplerate <= 600
        ):
            raise ValueError(f"{label}需要 0.25 至 600 秒、8 至 192 kHz 的单声道或双声道 WAV。")
        length = round(source.frames * rate / source.samplerate)
        if frames is None:
            frames = length
        elif abs(length - frames) > rate // 100:
            raise ValueError(f"{label}与伴奏相差超过 10 毫秒，请从同一起点导出等长音轨。")

        stream = None
        if source.samplerate != rate:
            stream = soxr.ResampleStream(source.samplerate, rate, channels)
        with sf.SoundFile(target, "x", rate, channels, subtype="PCM_24") as output:
            for block in source.blocks(65536, dtype="float32", always_2d=True):
                if not np.isfinite(block).all():
                    raise ValueError(f"{label}含有无效采样。")
                if channels == 1 and source.channels == 2:
                    block = block.mean(axis=1, keepdims=True)
                elif channels == 2 and source.channels == 1:
                    block = np.repeat(block, 2, axis=1)
                if stream is not None:
                    last = source.tell() == source.frames
                    block = stream.resample_chunk(block, last=last)
                output.write(block[: frames - output.frames])
            missing = frames - output.frames
            if source.tell() != source.frames or missing > rate // 100:
                raise ValueError(f"{label}读取不完整，请检查文件。")
            if missing:
                output.write(np.zeros((missing, channels), dtype="float32"))
    return frames


def import_song(
    *, song_id, title, original, backing, vocal, version="本地版", lyrics=None
):
    """检查全部输入后一次性加入曲库，保留源文件和已有版本。"""
    if not re.fullmatch("[a-z0-9_]{1,40}", song_id):
        raise ValueError("编号限 1 至 40 个小写英文字母、数字或下划线。")
    if not title.strip() or not version.strip():
        raise ValueError("标题和版本不能为空。")
    dest = library.SONGS / song_id
    for path in (dest, library.TAKES / song_id, library.RUNTIME / "keys" / song_id):
        if path.exists() or path.is_symlink():
            raise ValueError("该编号已有歌曲、录音或移调缓存，请换一个编号。")
    library.check_space()
    library.SONGS.mkdir(parents=True, exist_ok=True)
    # 曲库扫描会跳过点号开头的目录。临时文件和最终目录在同一个文件系统。
    with tempfile.TemporaryDirectory(dir=library.SONGS, prefix=".import-") as tmp:
        stage = Path(tmp)
        frames = _write_track(backing, stage / "backing.wav", "伴奏", 2)
        if lyrics is not None:
            with lyrics.open(encoding="utf-8-sig") as f:
                cues = library.parse_lyrics(f.read(200001), frames / library.RATE)
            library.save(stage / "lyrics.json", cues)
        _write_track(original, stage / "original.wav", "原曲", 2, frames)
        _write_track(vocal, stage / "vocal.wav", "导唱", 1, frames)
        mono, rate = sf.read(stage / "vocal.wav", dtype="float32")
        hz = np.round(score._measure(mono, rate), 2).tolist()
        lines = score.lines(hz)
        if not lines:
            raise ValueError("导唱中未检测到可练习的乐句，请检查音量和独唱音轨。")
        # 网页已单列第一句，每四句增加一个定位点。
        clips = [
            {"title": f"第 {i + 1} 句", "start": lines[i]["start"]}
            for i in range(4, len(lines), 4)
        ]
        library.save(
            stage / "guide.json",
            {
                "title": title.strip(),
                "version": version.strip(),
                "backingMethod": "provided",
                "hz": hz,
                "clips": clips,
            },
        )
        stage.rename(dest)
    return len(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", dest="song_id", required=True, help="唯一的歌曲编号")
    parser.add_argument("--title", required=True, help="歌曲标题")
    parser.add_argument("--version", "--edition", default="本地版", help="版本名称")
    parser.add_argument("--original", type=Path, required=True, help="完整原曲 WAV")
    parser.add_argument("--backing", type=Path, required=True, help="伴奏 WAV")
    parser.add_argument("--vocal", type=Path, required=True, help="独唱导唱 WAV")
    parser.add_argument("--lyrics", "--lrc", type=Path, help="可选的 UTF-8 格式 LRC 文件")
    args = parser.parse_args(argv)
    try:
        count = import_song(**vars(args))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(f"已导入《{args.title.strip()}》，共 {count} 句。刷新录音室即可选择。")


if __name__ == "__main__":
    main()
