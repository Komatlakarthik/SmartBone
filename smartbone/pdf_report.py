"""Printable A4 PDF report (white background) built with Pillow, no extra dependencies."""
import io
from datetime import datetime

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from smartbone.uncertainty import GREEN, RED, YELLOW
from smartbone.viz import PALETTES, render_views, slice_rgb

W, H = 1240, 1754            # A4 at 150 dpi
M = 80                       # page margin
INK, MUTED, LINE, ACCENT = (20, 24, 33), (96, 104, 118), (218, 222, 230), (65, 87, 255)


def _font(size, bold=False):
    for name in (("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf") if bold else
                 ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


F = {"h1": _font(40, True), "h2": _font(24, True), "b": _font(19, True), "t": _font(19), "s": _font(16),
     "xs": _font(14)}


class Page:
    def __init__(self, n):
        self.img = Image.new("RGB", (W, H), "white")
        self.d = ImageDraw.Draw(self.img)
        self.y = M
        self.n = n

    def text(self, x, s, font="t", fill=INK, width=None, gap=6):
        """Draw (wrapped) text at the current y; returns height used."""
        f = F[font]
        width = width or (W - M - x)
        lines, line = [], ""
        for word in str(s).split():
            test = (line + " " + word).strip()
            if self.d.textlength(test, font=f) <= width:
                line = test
            else:
                lines.append(line)
                line = word
        lines.append(line)
        lh = f.size + gap
        for i, ln in enumerate(lines):
            self.d.text((x, self.y + i * lh), ln, font=f, fill=fill)
        return lh * len(lines)

    def para(self, s, font="t", fill=INK, x=M, after=10, width=None):
        self.y += self.text(x, s, font, fill, width) + after

    def section(self, title):
        self.y += 18
        self.d.text((M, self.y), title.upper(), font=F["b"], fill=ACCENT)
        self.y += 30
        self.d.line((M, self.y, W - M, self.y), fill=LINE, width=2)
        self.y += 14

    def footer(self, total, case_id):
        self.d.line((M, H - 70, W - M, H - 70), fill=LINE, width=1)
        self.d.text((M, H - 58), f"SMART BONE · case {case_id} · research prototype, not a medical device",
                    font=F["xs"], fill=MUTED)
        t = f"page {self.n} / {total}"
        self.d.text((W - M - self.d.textlength(t, font=F["xs"]), H - 58), t, font=F["xs"], fill=MUTED)


def _status_icon(d, x, y, level):
    col = {"ok": (46, 160, 67), "warn": (220, 150, 20), "fail": (215, 40, 40)}[level]
    sym = {"ok": "OK", "warn": "!", "fail": "X"}[level]
    d.rounded_rectangle((x, y, x + 34, y + 24), 6, fill=col)
    tw = d.textlength(sym, font=F["xs"])
    d.text((x + 17 - tw / 2, y + 3), sym, font=F["xs"], fill="white")


def build_pdf(r, meta, th, palette="standard"):
    """r: stored result dict (prob, std, verts, faces, vunc, ap, lat, verdict, regions, quality, findings, ...).
    meta: {case_id, side, notes, cursor:[z,y,x], model:{...}}. Returns PDF bytes."""
    pal = PALETTES.get(palette, PALETTES["standard"])
    v, fnd = r["verdict"], r["findings"]
    case_id = meta.get("case_id") or "unnamed"
    pages = [Page(1)]
    p = pages[0]

    # ---- header
    p.d.rectangle((0, 0, W, 14), fill=ACCENT)
    p.d.text((M, p.y), "SMART BONE", font=F["h1"], fill=INK)
    p.d.text((M + 270, p.y + 14), "3D bone reconstruction report", font=F["h2"], fill=MUTED)
    p.y += 64
    info = [("Case ID", case_id), ("Side", meta.get("side") or "not stated"),
            ("Generated", datetime.now().strftime("%d %b %Y, %H:%M")),
            ("Method", f"Bi-planar CNN, {r['passes']} Monte Carlo dropout passes")]
    for i, (k, val) in enumerate(info):
        x = M + (i % 2) * 540
        yy = p.y + (i // 2) * 30
        p.d.text((x, yy), f"{k}:", font=F["b"], fill=MUTED)
        p.d.text((x + 120, yy), str(val), font=F["t"], fill=INK)
    p.y += 70
    p.d.rounded_rectangle((M, p.y, W - M, p.y + 58), 10, fill=(255, 247, 230), outline=(240, 200, 120))
    p.d.text((M + 16, p.y + 8), "Research prototype trained on synthetic X-rays (DRRs). Not a medical device and not a",
             font=F["s"], fill=(120, 80, 0))
    p.d.text((M + 16, p.y + 30), "replacement for CT or for clinical judgement. Results must be confirmed by a clinician.",
             font=F["s"], fill=(120, 80, 0))
    p.y += 76

    # ---- verdict
    p.section("Result")
    col = (46, 160, 67) if v["sufficient"] else (200, 35, 35)
    p.d.rounded_rectangle((M, p.y, W - M, p.y + 96), 12, fill=(240, 250, 242) if v["sufficient"] else (253, 238, 238),
                          outline=col, width=2)
    _status_icon(p.d, M + 20, p.y + 18, "ok" if v["sufficient"] else "fail")
    p.d.text((M + 66, p.y + 14), fnd["headline"], font=F["h2"], fill=col)
    p.d.text((M + 20, p.y + 54), f"Confidence score {v['score']:.0f} / 100", font=F["b"], fill=INK)
    # zone bar
    bx, bw, by = M + 420, W - 2 * M - 440, p.y + 58
    x = bx
    for frac, k in ((v["green"], GREEN), (v["yellow"], YELLOW), (v["red"], RED)):
        w = int(round(bw * frac))
        if w:
            p.d.rectangle((x, by, x + w, by + 16), fill=pal[k])
        x += w
    p.y += 108
    lab = f"High {100 * v['green']:.1f}%    Moderate {100 * v['yellow']:.1f}%    Low {100 * v['red']:.1f}%" \
          f"    (CT recommended when low > {100 * th.red_area_max:.0f}%)"
    p.para(lab, "s", MUTED, after=8)
    p.para(fnd["summary"], "t", after=6)
    p.para("Recommendation: " + fnd["recommendation"], "b", after=4)

    # ---- regions
    p.section("Regional confidence")
    cols = [M, M + 430, M + 590, M + 750, M + 910]
    for c, h in zip(cols, ["Region", "High", "Moderate", "Low", "Assessment"]):
        p.d.text((c, p.y), h, font=F["b"], fill=MUTED)
    p.y += 32
    for reg in r["regions"]:
        p.d.text((cols[0], p.y), reg["label"], font=F["t"], fill=INK)
        for c, k in zip(cols[1:4], ("green", "yellow", "red")):
            p.d.text((c, p.y), f"{100 * reg[k]:.0f}%", font=F["t"], fill=INK)
        st = reg["status"]
        p.d.text((cols[4], p.y), st, font=F["b"],
                 fill={"reliable": (46, 140, 60), "uncertain": (200, 130, 10), "unreliable": (200, 35, 35)}[st])
        p.y += 30
        p.d.line((M, p.y - 4, W - M, p.y - 4), fill=(238, 240, 244))
    p.y += 4

    # ---- input quality
    p.section("Input quality checks")
    for c in r["quality"]:
        _status_icon(p.d, M, p.y, c["level"])
        p.d.text((M + 48, p.y), c["title"], font=F["b"], fill=INK)
        p.y += 26
        p.para(c["detail"], "s", MUTED, x=M + 48, after=8)

    # ---- page 2: images
    p = Page(2)
    pages.append(p)
    p.section("Input radiographs (as analysed)")
    s = 300
    for i, (name, im) in enumerate((("Frontal (AP)", r["ap"]), ("Lateral", r["lat"]))):
        x = M + i * (s + 30)
        p.img.paste(Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).resize((s, s)).convert("RGB"), (x, p.y))
        p.d.text((x, p.y + s + 6), name, font=F["s"], fill=MUTED)
    p.y += s + 40

    p.section("3D reconstruction (confidence-coloured)")
    views = render_views(r["verts"], r["faces"], r["vunc"], th, size=340, palette=palette, background="#ffffff")
    for i, (name, im) in enumerate(views.items()):
        x = M + i * (340 + 20)
        p.img.paste(Image.fromarray(im).resize((340, 340)), (x, p.y))
        p.d.rectangle((x, p.y, x + 340, p.y + 340), outline=LINE)
        p.d.text((x + 8, p.y + 6), name, font=F["s"], fill=MUTED)
    p.y += 350
    x = M
    for k, txt in ((GREEN, "high confidence"), (YELLOW, "moderate"), (RED, "low confidence")):
        p.d.rectangle((x, p.y + 4, x + 18, p.y + 22), fill=pal[k])
        p.d.text((x + 26, p.y + 2), txt, font=F["s"], fill=MUTED)
        x += 230
    p.y += 40

    p.section("Cross-sections at the marked point")
    n = r["prob"].shape[0]
    z, y, x0 = (int(np.clip(c, 0, n - 1)) for c in (meta.get("cursor") or [n // 2] * 3))
    sl = [("Coronal", "Coronal (front)", y), ("Sagittal", "Sagittal (side)", x0), ("Axial", "Axial (top)", z)]
    for i, (name, plane, idx) in enumerate(sl):
        im = slice_rgb(r["prob"], r["std"], plane, idx, out_size=340)
        xx = M + i * (340 + 20)
        p.img.paste(Image.fromarray(im), (xx, p.y))
        p.d.text((xx, p.y + 346), f"{name} · slice {idx}", font=F["s"], fill=MUTED)
    p.y += 390
    p.para("Slices: grey = reconstructed bone, cyan = bone surface, yellow to red = disagreement between the "
           "Monte Carlo dropout passes (model uncertainty).", "xs", MUTED)

    # ---- page 3: reasoning, notes, technical
    p = Page(3)
    pages.append(p)
    p.section("Why this result")
    for reason in fnd["reasons"] or ["No specific issues were identified."]:
        p.d.ellipse((M + 4, p.y + 9, M + 12, p.y + 17), fill=MUTED)
        p.para(reason, "t", x=M + 26, after=10)
    if meta.get("notes"):
        p.section("Clinical notes")
        p.para(meta["notes"], "t")
    p.section("Technical details")
    md = meta.get("model") or {}
    for k, val in [("Model", md.get("name", "BiplanarRecon (2D-3D CNN encoder-decoder)")),
                   ("Checkpoint", md.get("ckpt", "-")), ("Output grid", f"{n}³ voxels"),
                   ("Uncertainty", f"Monte Carlo dropout, {r['passes']} passes; surface positional uncertainty in voxels"),
                   ("Zone thresholds", f"moderate ≥ {th.yellow:.2f} vx, low ≥ {th.red:.2f} vx; CT if low > "
                                       f"{100 * th.red_area_max:.0f}% of surface (calibrated on validation data)"),
                   ("Mesh", f"{len(r['verts']):,} vertices"),
                   ("Inputs", f"{meta.get('ap_name', 'frontal')} · {meta.get('lat_name', 'lateral')}")]:
        p.d.text((M, p.y), k, font=F["b"], fill=MUTED)
        p.y += p.text(M + 200, val, "t") + 8

    for pg in pages:
        pg.footer(len(pages), case_id)
    buf = io.BytesIO()
    pages[0].img.save(buf, "PDF", resolution=150.0, save_all=True, append_images=[pg.img for pg in pages[1:]])
    return buf.getvalue()
