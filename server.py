"""SMART BONE (AI 3D bone reconstruction): web UI + JSON API around the model.

  python server.py --ckpt runs/phantom/best.pt
    http://127.0.0.1:7861/          home page      (web/home.html)
    http://127.0.0.1:7861/clinical  clinical view  (web/clinical.html)
    http://127.0.0.1:7861/studio    pipeline view  (web/index.html)
"""
import argparse
import base64
import io
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import plotly
import torch
import uvicorn
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi import Request
from fastapi.responses import HTMLResponse, FileResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from scipy.sparse.csgraph import connected_components

from smartbone.analysis import findings, input_quality, regions
from smartbone.config import Thresholds
from smartbone.model import load_checkpoint
from smartbone.uncertainty import mc_predict, verdict
from smartbone.viz import _adjacency, display_mesh, extract_mesh, save_ply, slice_rgb, decimate_for_display
from smartbone.xray_io import preprocess_xray

ROOT = Path(__file__).parent
WEB = ROOT / "web"
PLANES = {"coronal": ("Coronal (front)", 1), "sagittal": ("Sagittal (side)", 2), "axial": ("Axial (top)", 0)}

app = FastAPI(title="SMART BONE: AI 3D Bone Reconstruction API")
CTX = {}                       # model, thresholds, ckpt name, examples
RESULTS = OrderedDict()        # id -> dict(prob, std, verts, faces, vunc)
GPU_LOCK = threading.Lock()


def _png_data_url(img):
    buf = io.BytesIO()
    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _to_temp(upload: UploadFile):
    data = upload.file.read()
    if not data:
        raise HTTPException(400, f"{upload.filename or 'file'} is empty")
    suffix = Path(upload.filename or "").suffix.lower()
    if data[128:132] == b"DICM" and suffix not in (".dcm", ".dicom"):
        suffix = ".dcm"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix or ".png")
    tmp.write(data)
    tmp.close()
    return tmp.name


def _profiles(prob, std):
    """Per-slice uncertainty profile and bone extent for each plane (timeline waveform)."""
    out, ext = {}, {}
    bone = prob >= 0.5
    region = prob >= 0.05
    for name, (_, axis) in PLANES.items():
        other = tuple(a for a in range(3) if a != axis)
        s = (std * region).sum(other) / np.maximum(region.sum(other), 1)
        out[name] = np.round(s, 4).tolist()
        idx = np.nonzero(bone.any(other))[0]
        ext[name] = [int(idx[0]), int(idx[-1])] if len(idx) else None
    return out, ext


@app.post("/api/reconstruct")
def api_reconstruct(ap: UploadFile = File(...), lat: UploadFile = File(...), passes: int = Form(20)):
    model, th = CTX["model"], CTX["th"]
    size = model.cfg.size
    passes = int(np.clip(passes, 2, 100))
    log, t0 = [], time.perf_counter()
    try:
        ap_path, lat_path = _to_temp(ap), _to_temp(lat)
        a, l = preprocess_xray(ap_path, size), preprocess_xray(lat_path, size)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, f"Could not read the X-rays: {e}")
    t1 = time.perf_counter()
    log += [dict(kind="load", view="ap", file=ap.filename, size=size), dict(kind="load", view="lat", file=lat.filename, size=size)]
    with GPU_LOCK:
        out = mc_predict(model, a, l, passes)
    t2 = time.perf_counter()
    log.append(dict(kind="mc", passes=passes, seconds=round(t2 - t1, 2), device=str(next(model.parameters()).device)))
    verts, faces, vunc = extract_mesh(out["prob"], out["std"])
    v = verdict(vunc, th)
    dv, df, du = display_mesh(verts, faces, vunc)
    dv, df, du = decimate_for_display(dv, df, du)
    small = np.zeros(len(dv), np.uint8)
    if len(dv):
        _, lab = connected_components(_adjacency(len(dv), df), directed=False)
        sizes = np.bincount(lab)
        small = (sizes[lab] < 0.01 * len(dv)).astype(np.uint8)
    t3 = time.perf_counter()
    log.append(dict(kind="mesh", vertices=int(len(verts)), faces=int(len(faces)), seconds=round(t3 - t2, 2)))
    log.append(dict(kind="verdict", message=v.message, score=v.score, sufficient=v.sufficient))
    regs = regions(verts, vunc, th)
    try:
        quality = input_quality(ap_path, lat_path, a, l)
    except Exception as e:  # quality checks must never block a result
        quality = [{"level": "warn", "title": "Quality checks unavailable", "detail": str(e)}]
    fnd = findings(v, regs, quality, th)

    rid = uuid.uuid4().hex[:12]
    RESULTS[rid] = dict(prob=out["prob"], std=out["std"], verts=verts, faces=faces, vunc=vunc, ap=a, lat=l,
                        verdict=asdict(v), regions=regs, quality=quality, findings=fnd, passes=passes,
                        ap_name=ap.filename, lat_name=lat.filename)
    while len(RESULTS) > 12:
        RESULTS.popitem(last=False)
    profiles, extents = _profiles(out["prob"], out["std"])
    return {
        "id": rid, "size": size, "elapsed": round(time.perf_counter() - t0, 2),
        "verdict": asdict(v), "thresholds": asdict(th), "log": log,
        "mesh": {  # display axes: x = right->left, y = anterior->posterior, z = up
            "x": np.round(dv[:, 2], 2).tolist() if len(dv) else [],
            "y": np.round(dv[:, 1], 2).tolist() if len(dv) else [],
            "z": np.round(-dv[:, 0], 2).tolist() if len(dv) else [],
            "i": df[:, 0].tolist() if len(df) else [], "j": df[:, 1].tolist() if len(df) else [],
            "k": df[:, 2].tolist() if len(df) else [],
            "u": np.round(du, 3).tolist() if len(du) else [], "small": small.tolist(),
        },
        "inputs": {"ap": _png_data_url(a), "lat": _png_data_url(l)},
        "profiles": profiles, "extents": extents,
        "regions": regs, "quality": quality, "findings": fnd, "passes": passes,
    }


def _get(rid):
    if rid not in RESULTS:
        raise HTTPException(404, "Result expired - reconstruct again")
    return RESULTS[rid]


@app.get("/api/slice/{rid}")
def api_slice(rid: str, plane: str = "coronal", index: int = 64, unc: int = 1, size: int = 320):
    r = _get(rid)
    if plane not in PLANES:
        raise HTTPException(400, "bad plane")
    size = int(np.clip(size, 64, 768))
    img = slice_rgb(r["prob"], r["std"], PLANES[plane][0], index, out_size=size, show_unc=bool(unc))
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "PNG")
    return Response(buf.getvalue(), media_type="image/png", headers={"Cache-Control": "no-store"})


@app.get("/api/volume/{rid}")
def api_volume(rid: str):
    """Whole result volume for client-side slicing: N^3 bytes of probability (0-255)
    followed by N^3 bytes of MC-dropout std (0-255 = 0-0.5). Lets the browser draw
    slices instantly instead of requesting one PNG per crosshair move."""
    r = _get(rid)
    p = (np.clip(r["prob"], 0, 1) * 255 + 0.5).astype(np.uint8)
    sd = (np.clip(r["std"] / 0.5, 0, 1) * 255 + 0.5).astype(np.uint8)
    return Response(p.tobytes() + sd.tobytes(), media_type="application/octet-stream",
                    headers={"X-Size": str(p.shape[0]), "Cache-Control": "private, max-age=3600"})


@app.get("/api/export/{rid}.ply")
def api_export(rid: str):
    r = _get(rid)
    path = Path(tempfile.mkdtemp()) / "smartbone_reconstruction.ply"
    save_ply(path, r["verts"], r["faces"], r["vunc"], CTX["th"])
    return FileResponse(path, filename="smartbone_reconstruction.ply")


@app.post("/api/report/{rid}.pdf")
def api_report(rid: str, meta: dict = Body(default={})):
    """Printable PDF. meta: {case_id, side, notes, palette, cursor:[z,y,x]}"""
    from smartbone.pdf_report import build_pdf
    r = _get(rid)
    meta = {k: meta.get(k) for k in ("case_id", "side", "notes", "palette", "cursor")}
    meta["notes"] = (meta.get("notes") or "")[:4000]
    meta.update(ap_name=r["ap_name"], lat_name=r["lat_name"],
                model={"name": "BiplanarRecon (2D-3D CNN encoder-decoder)", "ckpt": CTX["ckpt"]})
    with GPU_LOCK:  # PyVista off-screen rendering is not thread-safe
        pdf = build_pdf(r, meta, CTX["th"], palette=meta.get("palette") or "standard")
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in (meta.get("case_id") or "case"))
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="SMART_BONE_report_{safe}.pdf"'})


@app.get("/api/info")
def api_info():
    m = CTX["model"]
    return {"ckpt": CTX["ckpt"], "size": m.cfg.size, "dropout": m.cfg.dropout,
            "params_m": round(sum(p.numel() for p in m.parameters()) / 1e6, 2),
            "device": str(next(m.parameters()).device), "thresholds": asdict(CTX["th"]),
            "examples": [{"name": k} for k in CTX["examples"]]}


@app.get("/api/example/{name}/{view}")
def api_example(name: str, view: str):
    if name not in CTX["examples"] or view not in ("ap", "lat"):
        raise HTTPException(404)
    return FileResponse(CTX["examples"][name][view])


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse(WEB / "favicon.svg", media_type="image/svg+xml")


@app.get("/vendor/plotly.min.js")
def plotly_js():
    return FileResponse(Path(plotly.__file__).parent / "package_data" / "plotly.min.js", media_type="text/javascript")


def _page(name):
    """Serve an HTML page with every /web asset URL stamped with the file's mtime,
    so browsers fetch fresh CSS/JS after each edit instead of a stale cached copy."""
    import re
    html = (WEB / name).read_text(encoding="utf-8")

    def stamp(m):
        f = WEB / m.group(1)
        return f'/web/{m.group(1)}?v={int(f.stat().st_mtime)}' if f.is_file() else m.group(0)
    html = re.sub(r'/web/([\w./-]+\.(?:css|js|svg|json))', stamp, html)
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})


@app.get("/")
def home(request: Request):
    # Old links such as /?example=name opened the clinical view; keep them working.
    if request.url.query:
        return RedirectResponse(f"/clinical?{request.url.query}")
    return _page("home.html")


@app.get("/clinical")
def clinical():
    return _page("clinical.html")


@app.get("/studio")
def studio():
    return _page("index.html")


@app.middleware("http")
async def revalidate_assets(request, call_next):
    resp = await call_next(request)
    if request.url.path.startswith("/web/"):
        resp.headers["Cache-Control"] = "no-cache"   # always revalidate (cheap 304 via ETag)
    return resp


app.mount("/web", StaticFiles(directory=WEB), name="web")


def find_examples(dirs):
    ex = {}
    for d in dirs:
        for a in sorted(Path(d).glob("*_ap.png")):
            lat = a.with_name(a.name.replace("_ap.png", "_lat.png"))
            if lat.exists():
                ex[a.name[:-7]] = {"ap": a, "lat": lat}
    return ex


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=Path("runs/phantom/best.pt"))
    p.add_argument("--thresholds", type=Path)
    p.add_argument("--examples", type=Path, nargs="*", default=[Path("data/real"), Path("data/phantom/preview")])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7861)
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CTX["model"], _ = load_checkpoint(a.ckpt, device)
    CTX["th"] = Thresholds.load(a.thresholds or a.ckpt.parent / "thresholds.json")
    CTX["ckpt"] = str(a.ckpt)
    CTX["examples"] = find_examples(a.examples)
    print(f"SMART BONE -> http://{a.host}:{a.port}", flush=True)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
