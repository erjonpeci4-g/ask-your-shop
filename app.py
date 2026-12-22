"""The app: turns your files into a read-only database on this computer, answers questions about it, and serves the page."""
import gzip
import re
import tempfile
import threading
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from starlette.middleware.trustedhost import TrustedHostMiddleware

from shop.answer import Shop, ask
from shop.load import Unreadable, to_sqlite

HERE = Path(__file__).resolve().parent
STORE, EXAMPLE = HERE / "data/app", HERE / "app/examples/coffee_shop_sales.csv.gz"
BASE, ADDON = HERE / "models/qwen3-1.7b", HERE / "models/ask-your-shop-lora.safetensors"
PORT, LARGEST = 8021, 200 * 2**20

app = FastAPI()
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
model, now, lock = {"state": "loading"}, {}, threading.Lock()  # now: the shop that is open
loaded, unused = [], []  # the model once it is ready; old databases to delete


@app.middleware("http")
async def only_this_page(request: Request, call_next):
    """Other websites open in the same browser can't ask questions or read answers."""
    origin = request.headers.get("origin")
    if origin and origin not in (f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"):
        return Response(status_code=403)
    return await call_next(request)


def open_shop(files, name, example=False):
    path = STORE / f"shop-{time.time_ns()}.sqlite"
    rows = to_sqlite(files, path)
    shop = Shop(path)
    old = now.get("path")
    now.clear()
    now.update(shop=shop, path=path, name=name, example=example, answers=[],
               tables=[dict(name=t, rows=rows[t], columns=shop.schema.tables[t]) for t in rows],
               days=[min(d[2][:10] for d in shop.schema.dates), max(d[3][:10] for d in shop.schema.dates)] if shop.schema.dates else None)
    if old:
        unused.append(old)
    tidy()


def tidy():
    """Deletes databases nobody has open any more (Windows keeps a file until its last reader is gone)."""
    for p in list(unused):
        try:
            Path(p).unlink(missing_ok=True)
            unused.remove(p)
        except OSError:
            pass


@app.get("/")
def page():
    return FileResponse(HERE / "app/page.html", headers={"Cache-Control": "no-cache"})


@app.get("/archivo.woff2")
def font():
    return FileResponse(HERE / "app/fonts/archivo.woff2")


@app.get("/api/state")
def state():
    if "shop" not in now:
        return dict(model=model, shop=None)
    return dict(model=model, shop={k: now[k] for k in ("name", "example", "tables", "days", "answers")} | dict(today=now["shop"].today))


@app.post("/api/example")
def example():
    with tempfile.TemporaryDirectory() as folder, lock:
        file = Path(folder) / EXAMPLE.stem
        file.write_bytes(gzip.decompress(EXAMPLE.read_bytes()))
        open_shop([file], "Example coffee shop", True)
    return state()


@app.post("/api/files")
def files(files: list[UploadFile]):
    with tempfile.TemporaryDirectory() as folder, lock:
        paths, size = [], 0
        for f in files[:20]:
            name = re.sub(r"[^\w. -]", "_", Path(f.filename or "sales.csv").name)
            if not name.lower().endswith((".csv", ".tsv", ".txt", ".xlsx", ".xlsm")):
                raise HTTPException(422, f"{name} isn't a CSV or Excel file.")
            data = f.file.read(LARGEST + 1)
            size += len(data)
            if size > LARGEST:
                raise HTTPException(422, "These files are too big. The limit is 200 MB.")
            paths.append(Path(folder) / name)
            paths[-1].write_bytes(data)
        try:
            open_shop(paths, paths[0].stem.replace("_", " ") if len(paths) == 1 else f"{len(paths)} files")
        except Unreadable as e:
            raise HTTPException(422, str(e))
        except Exception as e:
            print("Could not read:", repr(e))
            raise HTTPException(422, "I couldn't read that file. Save it as CSV with one heading row and try again.")
    return state()


@app.delete("/api/shop")
def close():
    with lock:
        if "path" in now:
            unused.append(now["path"])
        now.clear()
        tidy()
    return state()


@app.put("/api/today")
async def today(request: Request):
    day = (await request.json()).get("today", "")
    if "shop" not in now or not re.fullmatch(r"\d{4}-\d\d-\d\d", day):
        raise HTTPException(422)
    now["shop"].today = day
    return state()


@app.post("/api/ask")
def answer(body: dict):
    question = " ".join(str(body.get("question", "")).split())[:300]
    if not question or "shop" not in now:
        raise HTTPException(422)
    if model["state"] != "ready":
        raise HTTPException(503, "The model is still starting.")
    with lock:
        t = time.perf_counter()
        got = ask(loaded[0], now["shop"], question, tries=12 if model["card"] else 4)
        got["seconds"] = round(time.perf_counter() - t, 1)
        now["answers"].insert(0, got)
    return got


def start():
    try:
        from shop.ask import Model
        it = Model(BASE, ADDON)
        model.update(card=it.device == "cuda")
        it.ask([("a", "b")], longest=2)
        loaded.append(it)
        model.update(state="ready")
    except Exception as e:
        model.update(state="failed", problem=str(e))
        raise


if __name__ == "__main__":
    STORE.mkdir(parents=True, exist_ok=True)
    for f in STORE.glob("shop-*"):
        f.unlink(missing_ok=True)
    threading.Thread(target=start, daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
