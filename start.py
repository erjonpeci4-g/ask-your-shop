"""Sets everything up and opens Ask Your Shop. Run it again any time; only the first start is slow.

python start.py

First start: installs the Python packages (PyTorch, about 3 GB for NVIDIA cards), downloads Qwen3-1.7B from
Hugging Face (4.1 GB), then opens the page. After that nothing goes online: questions are answered on this computer.
"""
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import venv
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV = HERE / ".venv-app"
PY = ENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
URL = "http://127.0.0.1:8021"
CARD = shutil.which("nvidia-smi") is not None
TORCH = ["torch==2.11.0", "--index-url", "https://download.pytorch.org/whl/" + ("cu128" if CARD else "cpu")]
QWEN = "https://huggingface.co/Qwen/Qwen3-1.7B/resolve/main/"
FILES = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "LICENSE", "model.safetensors.index.json",
         "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
BASE = HERE / "models/qwen3-1.7b"

_look_up = socket.getaddrinfo
socket.getaddrinfo = lambda *a, **k: sorted(_look_up(*a, **k), key=lambda r: r[0] != socket.AF_INET)  # some home networks hang on IPv6


def running():
    try:
        return urllib.request.urlopen(URL + "/api/state", timeout=3).status == 200
    except OSError:
        return False


def packages():
    done, wanted = ENV / "installed.txt", (HERE / "requirements.txt").read_text() + " ".join(TORCH)
    if PY.exists() and done.exists() and done.read_text() == wanted:
        return
    print("Installing the Python packages (the first time this takes a few minutes)...", flush=True)
    if not PY.exists():
        venv.create(ENV, with_pip=True)
    pip = [PY, "-m", "pip", "install", "-q", "--disable-pip-version-check"]
    subprocess.run(pip + TORCH, check=True)
    subprocess.run(pip + ["-r", HERE / "requirements.txt"], check=True)
    done.write_text(wanted)


def download(name):
    path = BASE / name
    part = path.with_suffix(path.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    ask = urllib.request.Request(QWEN + name, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(ask, timeout=60) as r:
        if r.status != 206:
            have = 0
        size, last = have + int(r.headers.get("Content-Length", 0)), 0
        with open(part, "ab" if have else "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                have += len(chunk)
                if size > 50e6 and time.time() - last > 5:
                    print(f"  {name}: {have / 1e9:.2f} of {size / 1e9:.2f} GB", flush=True)
                    last = time.time()
    if size and have < size:
        raise OSError(f"{name} stopped early")
    part.replace(path)


def model():
    missing = [f for f in FILES if not (BASE / f).exists()]
    if not missing:
        return
    print("Downloading Qwen3-1.7B from Hugging Face (4.1 GB, only the first time)...", flush=True)
    BASE.mkdir(parents=True, exist_ok=True)
    for name in missing:
        for attempt in range(5):  # goes on from where it stopped
            try:
                download(name)
                break
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(3)


def open_page():
    for _ in range(600):
        if running():
            print(f"Ready: {URL}  (press Ctrl+C here to stop)", flush=True)
            return webbrowser.open(URL)
        time.sleep(1)


if __name__ == "__main__":
    if sys.version_info < (3, 11):
        sys.exit("This needs Python 3.11 or newer: https://www.python.org/downloads")
    if running():
        print(f"Already running: {URL}")
        webbrowser.open(URL)
        sys.exit()
    if not CARD:
        print("No NVIDIA graphics card found. It works without one, but an answer takes much longer.")
    try:
        packages()
        model()
        threading.Thread(target=open_page, daemon=True).start()
        subprocess.run([PY, "-X", "utf8", HERE / "app.py"], cwd=HERE)
    except subprocess.CalledProcessError as e:
        sys.exit(f"This step failed: {' '.join(map(str, e.cmd))}")
    except OSError as e:
        sys.exit(f"Something went wrong: {e}. Check your internet connection and run this again.")
    except KeyboardInterrupt:
        pass
