"""检查本地变声环境。仅在指定 --download 后下载公开引擎。"""

from __future__ import annotations

import argparse
import hashlib
import sys
from http.client import HTTPException
from importlib.util import find_spec
from pathlib import Path
from urllib.request import Request, urlopen

ENGINE = Path(__file__).resolve().parents[1] / "models" / "yingmusic_svc"
PRESETS = ("svc_base", "svc_live", "svc_mine", "svc_stage")
LIVE_SHA256 = "c32cd451232973441a58664710652377478b5e76e3daa47ffd4cee88a43480dd"
LIVE_SIZE = 117231776
PYTHON_MODULES = (
    "torch",
    "torchaudio",
    "transformers",
    "huggingface_hub",
    "safetensors",
    "librosa",
    "soundfile",
    "numpy",
    "scipy",
    "yaml",
    "munch",
    "matplotlib",
    "dac",
    "einops",
    "tqdm",
    "parselmouth",
)
SOURCE_REV = "4974a80c6044c4557059548409379f6365129f88"
SOURCE_URL = "https://raw.githubusercontent.com/GiantAILab/YingMusic-SVC/"
SOURCE_API = "https://api.github.com/repos/GiantAILab/YingMusic-SVC/contents/"
SOURCES = {
    "LICENSE.txt": "ed2dd0b2f167db4266b9c18767c7dba5c9e780f11f06f884fb0cf6165d9342a4",
    "configs/YingMusic-SVC.yml": "8e12dfa7d2e5ebf3cd8602ff9d20c03399d3f165d384018980de4675077e9b09",
    "modules/audio.py": "74d065258b7a4ea94fea8469e95710664eda79ef968a49fed63942fe8f738dde",
    "modules/bigvgan/activations.py": "3ba94028aebabfc994bcd746bf9cbe92ecace528434c922c480be6ada182cad6",
    "modules/bigvgan/alias_free_activation/torch/__init__.py": "2e3138e1052e377ba2e51ea59c7d5d255a519559001757af21dbec4cb9c22471",
    "modules/bigvgan/alias_free_activation/torch/act.py": "0b92766f905251989a160f265f672cf76bce1726f7e1d6df63fa7fc403970219",
    "modules/bigvgan/alias_free_activation/torch/filter.py": "acf2257276e617dd3161e53abc0a1582e586a3d2d618a43235c7f83818b4e179",
    "modules/bigvgan/alias_free_activation/torch/resample.py": "2c7d4c3e897a0b49d2028dc738145429d3e11871bb3c15e8f610c63728ef1bf2",
    "modules/bigvgan/bigvgan.py": "e8d71c23f98112304c1f9a9eab6d5ae851aa786eb2cd97df0ebf9d36ce2800e1",
    "modules/bigvgan/env.py": "54ae665797fbb20ed3fc9b856be688f6b8a903b0bed8ff7edabff81dd9cdcd33",
    "modules/bigvgan/meldataset.py": "691e8413fb4c65ee3f603a43b19bdd69652a06a150ce82e72c43363cd268dfc6",
    "modules/bigvgan/utils.py": "82217648462eda8b9a2da977eb73f904d627d66f406f9eb70694e4b66146524d",
    "modules/campplus/DTDNN.py": "a29c0629ba070f33137d37b6ab048b0315fc2595136aaf6d2f785835eda7f884",
    "modules/campplus/layers.py": "b9d9ba3c7224a08c5af6190ffbff815d715e6317601e328d19b116e12055167a",
    "modules/commons.py": "ddf7151c24f7ddab94afa012743ed86b27b3c8c41e3aa826e7877c72e799831d",
    "modules/diffusion_transformer.py": "c32dd8918d8057cea2006db44ec6f197da17de0b117b80afc1c6abf6bbe94be2",
    "modules/encodec.py": "83dc7d439fa150e8cc8ca1bb071b98ca91109b7fbb08a322ad34d8f4c3efd3dc",
    "modules/f0_fix.py": "1b1a55ab2b68ce029bfed5a61febcf6a7014edc2a18ecc0cf8ef0965db3db67c",
    "modules/flow_matching.py": "6357ee9fd392b3ad8196be5d9d0efa59a1334facef41b9967ff04e02983c4660",
    "modules/length_regulator.py": "3ab126a179447a50508d0e953d4230f759b92c1291d24691af03dd3ab9661ed1",
    "modules/rmvpe.py": "9bdedba5f1df2bda21c603f4e8f2999cd0ab44aeb53f6fe6fc8a3645b3c87a7a",
    "modules/wavenet.py": "465b201d20c95b93ccaa8f9966042a9f071d5a45362732f4326d13278e80c2ed",
}
BASE_REPO = "GiantAILab/YingMusic-SVC"
BASE_REV = "976a1828ec26e0dfdca931e38e89288a220aedee"
BASE_FILE = "YingMusic-SVC-full.pt"
BASE_SHA256 = "8e4b83e18669b046be79e7c6a979ad33f162d2a75c40213d998ad5687d7c6054"

# RMVPE and CAMPPlus use an explicit cache. BigVGAN and Whisper use HF_HUB_CACHE.
HUB_MODELS = (
    (
        "lj1995/VoiceConversionWebUI",
        "e6d0c1a17da07c33557852f9dfa2bd44cc75737d",
        "",
        {
            "rmvpe.pt": "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193",
        },
    ),
    (
        "funasr/campplus",
        "e4b6ede7ce16997aff4ae69fbca1f0175e2afede",
        "",
        {
            "campplus_cn_common.bin": "3388cf5fd3493c9ac9c69851d8e7a8badcfb4f3dc631020c4961371646d5ada8",
        },
    ),
    (
        "nvidia/bigvgan_v2_44khz_128band_512x",
        "95a9d1dcb12906c03edd938d77b9333d6ded7dfb",
        "hf_cache",
        {
            "config.json": "65b7f487bfaf15256056a75f6667ef5f640214c981922a111927873705ea4ddb",
            "bigvgan_generator.pt": "d9fe7ec6bd0b44ed9d66973d5012d8181c1570b01e5c72df51973e241dccd357",
        },
    ),
    (
        "openai/whisper-small",
        "973afd24965f72e36ca33b3055d56a652f456b4d",
        "hf_cache",
        {
            "config.json": "e6a2b489da1b5aed65a8eb8d1e7466fa867ad5643a8bc138ba708bd56b2875c4",
            "preprocessor_config.json": "9b5cd03a36fbb8a627c64d98a5b5b126ead95a77720723944487311f0110b666",
            "model.safetensors": "1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b",
        },
    ),
)


def _cache_root(cache, repo):
    return cache / ("models--" + repo.replace("/", "--"))


def _digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _file_issue(path, checksum, full, *, cache=None):
    if not path.is_file() or not path.stat().st_size:
        return f"缺少 {path}"
    if full and _digest(path) != checksum:
        return f"SHA-256 不匹配，请先移走再重新安装 {cache or path}"
    return None


def _public_issues(engine, full):
    for name, checksum in SOURCES.items():
        yield _file_issue(engine / name, checksum, full)
    checkpoints = engine / "checkpoints"
    yield _file_issue(checkpoints / BASE_FILE, BASE_SHA256, full)
    for repo, revision, folder, files in HUB_MODELS:
        root = _cache_root(checkpoints / folder, repo)
        ref = root / "refs/main"
        if not ref.is_file() or ref.read_bytes() != revision.encode():
            yield f"缺少或版本不匹配 {ref}"
        for name, checksum in files.items():
            yield _file_issue(
                root / "snapshots" / revision / name, checksum, full, cache=root
            )


def _user_issues(engine, preset, full):
    if preset != "svc_base":
        adapter = engine / "live06.safetensors"
        if not adapter.is_file() or adapter.stat().st_size != LIVE_SIZE:
            yield f"缺少或文件大小不匹配 {adapter}"
        elif full:
            yield _file_issue(adapter, LIVE_SHA256, True)
    for name in ("a.wav",) if preset == "svc_base" else ("a.wav", "b.wav"):
        path = engine / "prompts" / name
        if not path.is_file() or not path.stat().st_size:
            yield f"请放入音色参考 {path}"
        elif full:
            import soundfile as sf

            try:
                info = sf.info(path)
                if info.format not in {"WAV", "WAVEX"} or not 5 <= info.duration <= 15:
                    yield f"请使用 5 至 15 秒的 WAV 文件 {path}"
            except (RuntimeError, OSError):
                yield f"无法读取音色参考 {path}"


def _missing_modules():
    return [name for name in PYTHON_MODULES if find_spec(name) is None]


def available(preset: str = "svc_base", engine: Path = ENGINE) -> bool:
    """Fast local check for the UI. Never import the engine or hash weights here."""
    try:
        return (
            preset in PRESETS
            and not any(_user_issues(engine, preset, False))
            and not any(_public_issues(engine, False))
            and not _missing_modules()
        )
    except OSError:
        return False


def _download(engine):
    from huggingface_hub import hf_hub_download

    for name, checksum in SOURCES.items():
        path = engine / name
        if not path.exists():
            print(f"获取 {name}", flush=True)
            try:
                with urlopen(f"{SOURCE_URL}{SOURCE_REV}/{name}", timeout=15) as response:
                    data = response.read(1024 * 1024)
            except (HTTPException, OSError):
                request = Request(
                    f"{SOURCE_API}{name}?ref={SOURCE_REV}",
                    headers={"Accept": "application/vnd.github.raw+json"},
                )
                with urlopen(request, timeout=45) as response:
                    data = response.read(1024 * 1024)
            if hashlib.sha256(data).hexdigest() != checksum:
                raise ValueError(f"上游内容校验失败 {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as dest:
                dest.write(data)
        elif _digest(path) != checksum:
            raise ValueError(f"保留已有的不同版本，请先移走 {path}")
    checkpoints = engine / "checkpoints"
    if not (checkpoints / BASE_FILE).exists():
        print(f"获取 {BASE_REPO}/{BASE_FILE}", flush=True)
        hf_hub_download(
            BASE_REPO, BASE_FILE, revision=BASE_REV, local_dir=checkpoints, token=False
        )
    for repo, revision, folder, files in HUB_MODELS:
        cache = checkpoints / folder
        root = _cache_root(cache, repo)
        ref = root / "refs/main"
        if ref.exists() and ref.read_bytes() != revision.encode():
            raise ValueError(f"保留已有的不同版本，请先移走缓存目录 {root}")
        for name in files:
            if not (root / "snapshots" / revision / name).is_file():
                print(f"获取 {repo}/{name}", flush=True)
                hf_hub_download(
                    repo, name, revision=revision, cache_dir=cache, token=False
                )
        # A commit-pinned Hub download does not populate the offline 'main' lookup.
        if not ref.exists():
            ref.parent.mkdir(parents=True, exist_ok=True)
            with ref.open("x", encoding="ascii") as dest:
                dest.write(revision)
    (engine / "prompts").mkdir(exist_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        "--offline",
        action="store_true",
        help="离线校验文件和参考音频（默认）",
    )
    mode.add_argument(
        "--download", action="store_true", help="下载并校验公开引擎，约 2.4 GB"
    )
    parser.add_argument(
        "--preset",
        choices=PRESETS,
        default="svc_base",
        help="要检查的模式，默认 svc_base",
    )
    args = parser.parse_args(argv)
    missing = _missing_modules()
    if missing:
        print("缺少 Python 模块 " + ", ".join(missing), file=sys.stderr)
        print("请运行 python -m pip install -r requirements-svc.txt", file=sys.stderr)
        return 1
    try:
        if args.download:
            _download(ENGINE)
        issues = list(filter(None, _public_issues(ENGINE, True)))
        user_issues = list(filter(None, _user_issues(ENGINE, args.preset, True)))
    except (OSError, ValueError, HTTPException, ImportError, RuntimeError) as exc:
        print(f"安装或检查失败。{exc}", file=sys.stderr)
        return 1
    if issues:
        for issue in issues[:4]:
            print(issue, file=sys.stderr)
        if len(issues) > 4:
            print(f"另有 {len(issues) - 4} 项公开文件需要补齐。", file=sys.stderr)
        print(
            "可运行 python tools/setup_engine.py --download 安装公开引擎。",
            file=sys.stderr,
        )
    else:
        print("公开引擎文件校验通过。")
    for issue in user_issues:
        print(issue, file=sys.stderr)
    if issues or (user_issues and not args.download):
        return 1
    if not user_issues:
        print(f"{args.preset} 所需文件已就绪。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
