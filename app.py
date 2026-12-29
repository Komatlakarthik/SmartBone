"""Gradio demo: upload AP + lateral X-ray -> rotatable 3D bone with confidence colours + verdict.

  python app.py --ckpt runs/default/best.pt
"""
import argparse
import tempfile
from pathlib import Path

import gradio as gr
import numpy as np
import torch

from smartbone.config import Thresholds
from smartbone.model import load_checkpoint
from smartbone.pipeline import reconstruct
from smartbone.viz import CAMERAS, MODES, plotly_figure, save_ply, slice_rgb

DISCLAIMER = ("Research prototype trained on synthetic X-rays (DRRs). Not a medical device and "
              "not a replacement for CT. The colours show where the model is unsure of the bone surface.")

CSS = """
.gradio-container {max-width: 1400px !important}
#title h1 {margin-bottom: 0}
#title p {opacity: .75; margin-top: 4px}
.verdict-card {border-radius: 14px; padding: 18px 20px; color: #0f172a; border: 1px solid rgba(0,0,0,.06)}
.verdict-card h2 {margin: 0 0 6px 0; font-size: 1.35rem}
.verdict-card .score {font-size: 2.6rem; font-weight: 800; line-height: 1}
.verdict-card .score span {font-size: 1rem; font-weight: 500; opacity: .6}
.zone-bar {display: flex; height: 16px; border-radius: 8px; overflow: hidden; margin: 14px 0 8px}
.zone-legend {display: flex; gap: 16px; font-size: .9rem; flex-wrap: wrap}
.dot {display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px}
.rule {font-size: .8rem; opacity: .7; margin-top: 10px}
"""

G, Y, R = "#2ea043", "#f0aa1e", "#d72828"


def verdict_html(v, th):
    ok = v.sufficient
    bg = "linear-gradient(135deg,#e8f7ec,#f6fff8)" if ok else "linear-gradient(135deg,#fdecec,#fff7f7)"
    accent = G if ok else R
    icon = "✅" if ok else "⚠️"
    title = "Reconstruction sufficient" if ok else "Low confidence: recommend CT scan"
    seg = lambda c, f: f'<div style="width:{100 * f:.2f}%;background:{c}"></div>' if f > 0 else ""  # noqa: E731
    return f"""
<div class="verdict-card" style="background:{bg};border-left:8px solid {accent}">
  <h2>{icon} {title}</h2>
  <div class="score">{v.score:.0f}<span> / 100 confidence</span></div>
  <div class="zone-bar">{seg(G, v.green)}{seg(Y, v.yellow)}{seg(R, v.red)}</div>
  <div class="zone-legend">
    <div><span class="dot" style="background:{G}"></span>High {100 * v.green:.1f}%</div>
    <div><span class="dot" style="background:{Y}"></span>Moderate {100 * v.yellow:.1f}%</div>
    <div><span class="dot" style="background:{R}"></span>Low {100 * v.red:.1f}%</div>
  </div>
  <div class="rule">Share of the bone surface in each zone. Recommends CT when red &gt; {100 * th.red_area_max:.0f}%.
  Red = surface could be off by ≥ {th.red:.2f} voxels, yellow ≥ {th.yellow:.2f}.</div>
</div>"""


EMPTY_CARD = ('<div class="verdict-card" style="background:#f1f5f9;border-left:8px solid #94a3b8">'
              '<h2>No reconstruction yet</h2>Upload a frontal and a lateral X-ray of the same knee, '
              'or pick an example below, then press <b>Reconstruct</b>.</div>')


def build(ckpt, thresholds_path=None, examples_dir=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(ckpt, device)
    th = Thresholds.load(thresholds_path or Path(ckpt).parent / "thresholds.json")
    size = model.cfg.size

    def figure(r, mode, camera, opacity, hide_frag):
        if r is None:
            return plotly_figure(np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros(0), th, camera=camera)
        return plotly_figure(r.verts, r.faces, r.vunc, th, mode=mode, camera=camera,
                             opacity=opacity, min_fragment=0.01 if hide_frag else 0.0)

    def slices(r, plane, index, show_unc):
        if r is None:
            return None
        return slice_rgb(r.prob, r.std, plane, index, show_unc=show_unc)

    def run(ap_file, lat_file, passes, mode, camera, opacity, hide_frag, plane, index, show_unc):
        if ap_file is None or lat_file is None:
            raise gr.Error("Please upload both the frontal (AP) and the lateral X-ray.")
        r = reconstruct(model, ap_file, lat_file, th, int(passes))
        ply = Path(tempfile.mkdtemp()) / "smartbone_reconstruction.ply"
        save_ply(ply, r.verts, r.faces, r.vunc, th)
        return (r, figure(r, mode, camera, opacity, hide_frag), verdict_html(r.verdict, th), str(ply),
                slices(r, plane, index, show_unc), r.ap, r.lat)

    with gr.Blocks(title="SMART BONE | AI 3D Bone Reconstruction") as demo:
        state = gr.State(None)
        gr.Markdown("# 🦴 SMART BONE\n3D bone reconstruction from two X-rays, with a built-in reliability check. "
                    + DISCLAIMER, elem_id="title")
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=320):
                with gr.Group():
                    with gr.Row():
                        ap_in = gr.Image(label="Frontal (AP) X-ray", type="filepath", height=230,
                                         sources=["upload", "clipboard"])
                        lat_in = gr.Image(label="Lateral X-ray", type="filepath", height=230,
                                          sources=["upload", "clipboard"])
                passes = gr.Slider(5, 50, value=20, step=5, label="Monte Carlo dropout passes",
                                   info="More passes = steadier confidence map, slower")
                btn = gr.Button("Reconstruct", variant="primary", size="lg")
                verdict_out = gr.HTML(EMPTY_CARD)
                ply_out = gr.File(label="Download mesh (.ply: 3D Slicer / MeshLab)")
                pairs = []
                for d in examples_dir or []:
                    for a in sorted(Path(d).glob("*_ap.png")):
                        lat = Path(str(a).replace("_ap.png", "_lat.png"))
                        if lat.exists():
                            pairs.append([str(a), str(lat)])
                if pairs:
                    gr.Examples(pairs, [ap_in, lat_in], label="Examples (synthetic phantoms + real knee)")

            with gr.Column(scale=2):
                with gr.Tabs():
                    with gr.Tab("3D model"):
                        with gr.Row():
                            mode = gr.Radio(MODES, value=MODES[0], label="Colouring", scale=3)
                            camera = gr.Dropdown(list(CAMERAS), value="Oblique", label="View", scale=2)
                        with gr.Row():
                            opacity = gr.Slider(0.3, 1.0, value=1.0, step=0.05, label="Opacity", scale=3)
                            hide_frag = gr.Checkbox(False, label="Hide small fragments", scale=2,
                                                    info="display only; they still count in the verdict")
                        plot = gr.Plot(figure(None, MODES[0], "Oblique", 1.0, False), show_label=False)
                    with gr.Tab("Slices"):
                        with gr.Row():
                            plane = gr.Radio(["Coronal (front)", "Sagittal (side)", "Axial (top)"],
                                             value="Coronal (front)", label="Plane", scale=3)
                            show_unc = gr.Checkbox(True, label="Uncertainty overlay", scale=1)
                        index = gr.Slider(0, size - 1, value=size // 2, step=1, label="Slice")
                        slice_img = gr.Image(show_label=False, height=460, interactive=False)
                        gr.Markdown("Grey = predicted bone · cyan = surface · yellow → red = MC-dropout "
                                    "disagreement (uncertainty) inside the volume.")
                    with gr.Tab("Model input"):
                        with gr.Row():
                            ap_pre = gr.Image(label="AP after preprocessing", interactive=False, height=360)
                            lat_pre = gr.Image(label="Lateral after preprocessing", interactive=False, height=360)

        view_inputs = [state, mode, camera, opacity, hide_frag]
        slice_inputs = [state, plane, index, show_unc]
        btn.click(run, [ap_in, lat_in, passes, mode, camera, opacity, hide_frag, plane, index, show_unc],
                  [state, plot, verdict_out, ply_out, slice_img, ap_pre, lat_pre])
        for c in (mode, camera, opacity, hide_frag):
            c.change(figure, view_inputs, plot)
        for c in (plane, index, show_unc):
            c.change(slices, slice_inputs, slice_img)
    return demo


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=Path("runs/default/best.pt"))
    p.add_argument("--thresholds", type=Path)
    p.add_argument("--examples", type=Path, nargs="*", default=[Path("data/phantom/preview"), Path("data/real")])
    p.add_argument("--share", action="store_true")
    a = p.parse_args()
    build(a.ckpt, a.thresholds, a.examples).launch(
        share=a.share, css=CSS, theme=gr.themes.Soft(primary_hue="sky", neutral_hue="slate"))
