"""Local launcher. A one-time fragment is exchanged without appearing in HTTP request URLs."""

import http.client
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
from stage.library import RUNTIME
from stage.server import HOST, ORIGIN, PORT, SESSION


def call(path):
    try:
        meta = json.loads(SESSION.read_text())
        # Never send authorization to a different listener after a stale session.
        p = psutil.Process(meta["pid"])
        if (
            p.uids().real != os.getuid()
            or p.cwd() != str(ROOT)
            or p.cmdline()[-2:] != ["-m", "stage.server"]
        ):
            return None
        if not any(
            c.status == "LISTEN" and c.laddr == (HOST, PORT)
            for c in p.net_connections("inet")
        ):
            return None
        conn = http.client.HTTPConnection(HOST, PORT, timeout=5)
        conn.request("POST", path, headers={"Authorization": "Bearer " + meta["token"]})
        r = conn.getresponse()
        body = json.loads(r.read())
        conn.close()
        if r.status == 400:
            sys.exit(body["error"])
        if r.status == 200:
            return body
    except (OSError, KeyError, ValueError, http.client.HTTPException, psutil.Error):
        return None


def main():
    os.umask(0o077)
    RUNTIME.mkdir(exist_ok=True)
    if "--stop" in sys.argv:
        print("翻唱录音室已关闭。" if call("/api/shutdown") else "翻唱录音室没有运行。")
        return
    info = call("/api/ticket")
    resume = None
    if info and "--reload" in sys.argv:
        previous = json.loads(SESSION.read_text())
        if not call("/api/shutdown"):
            sys.exit("未能安全关闭旧服务，请稍后重试。")
        for _ in range(100):
            if not SESSION.exists():
                break
            time.sleep(0.05)
        else:
            sys.exit("旧服务仍在退出，请稍后重试。")
        resume = previous["token"].encode("ascii")
        info = None
    if not info:
        env = {
            k: os.environ[k]
            for k in (
                "HOME",
                "LANG",
                "TMPDIR",
                "USER",
                "LOGNAME",
                "__CF_USER_TEXT_ENCODING",
            )
            if k in os.environ
        }
        env.update(
            PATH="/opt/homebrew/bin:/usr/bin:/bin",
            PYTHONDONTWRITEBYTECODE="1",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
        )
        # Pass the existing credential through an inherited pipe only.
        if resume:
            env["VOICESTAGE_RELOAD"] = "1"
        with (RUNTIME / "server.log").open("ab") as log:
            proc = subprocess.Popen(
                [sys.executable, "-m", "stage.server"],
                cwd=ROOT,
                env=env,
                stdin=subprocess.PIPE if resume else subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
            )
            if resume:
                with proc.stdin as channel:
                    channel.write(resume)
        for _ in range(150):
            if proc.poll() is not None:
                break
            time.sleep(0.12)
            info = call("/api/ticket")
            if info:
                break
    if not info:
        sys.exit("无法打开翻唱录音室，请检查本机端口及 runtime/server.log。")
    if "--no-browser" not in sys.argv:
        subprocess.run(["/usr/bin/open", ORIGIN + "/#" + info["ticket"]], check=True)
    print("翻唱录音室已在本机运行。")


if __name__ == "__main__":
    main()
