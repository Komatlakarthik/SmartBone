"""Mesh extraction, confidence colouring and export (Plotly / PyVista / PLY / NIfTI)."""
from pathlib import Path

import numpy as np
from scipy import ndimage

from smartbone.config import Thresholds
from smartbone.uncertainty import classify, GREEN, YELLOW, RED

COLORS = {GREEN: (46, 160, 67), YELLOW: (240, 170, 30), RED: (215, 40, 40)}
# Colour-vision-deficiency-safe alternative (Okabe-Ito blue / yellow / vermillion):
# the three zones differ in lightness and hue for all common colour-blindness types.
PALETTES = {
    "standard": COLORS,
    "cvd": {GREEN: (0, 114, 178), YELLOW: (240, 228, 66), RED: (213, 94, 0)},
}
LABELS = {GREEN: "high confidence", YELLOW: "moderate", RED: "low confidence"}


def extract_mesh(prob, std, level=0.5, step=1):
    """Marching cubes on the mean probability.

    Returns verts (N,3) in voxel coords (z,y,x), faces (M,3), per-vertex uncertainty.

    Vertex uncertainty is the *positional* uncertainty of the surface in voxels,
    sigma_x ~= std(p) / |grad p| (first-order error propagation). Raw std always
    peaks on the p = 0.5 surface, even where the edge is crisp; dividing by the
    gradient turns it into "how far could this surface plausibly move".
    """
    from skimage.measure import marching_cubes
    if prob.max() < level:
        return np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros(0)
    verts, faces, _, _ = marching_cubes(prob, level=level, step_size=step)
    vunc = surface_uncertainty(prob, std, verts)
    return verts, faces, vunc


def surface_uncertainty(prob, std, verts, max_vox=10.0):
    grad = np.sqrt(sum(g ** 2 for g in np.gradient(prob.astype(np.float32))))
    pts = verts.T
    s = ndimage.map_coordinates(std, pts, order=1, mode="nearest")
    g = ndimage.map_coordinates(grad, pts, order=1, mode="nearest")
    return np.clip(s / np.maximum(g, s / max_vox + 1e-6), 0, max_vox).astype(np.float32)


def vertex_colors(vunc, th: Thresholds, palette="standard"):
    cls = classify(vunc, th)
    pal = PALETTES.get(palette, COLORS)
    lut = np.array([pal[GREEN], pal[YELLOW], pal[RED]], np.uint8)
    return lut[cls], cls


# ------------------------------------------------------------------ display mesh
def _adjacency(n, faces):
    from scipy import sparse
    i = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 1], faces[:, 2], faces[:, 0]])
    j = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1], faces[:, 2]])
    a = sparse.coo_matrix((np.ones(len(i), np.float32), (i, j)), shape=(n, n)).tocsr()
    a.data[:] = 1.0
    return a


def display_mesh(verts, faces, vunc, smooth_iter=12, color_iter=3, min_fragment=0.0):
    """Nicer-looking copy of the mesh for display only (the verdict is computed on
    the raw mesh). Taubin smoothing removes voxel stair-steps without shrinking the
    bone; uncertainty is averaged over a few mesh neighbours to remove speckle.
    min_fragment > 0 hides disconnected pieces smaller than that share of vertices."""
    if len(verts) == 0:
        return verts, faces, vunc
    a = _adjacency(len(verts), faces)
    deg = np.asarray(a.sum(1)).ravel()
    deg[deg == 0] = 1
    v = verts.astype(np.float64).copy()
    for _ in range(smooth_iter):
        for f in (0.5, -0.53):                     # Taubin lambda / mu
            v += f * (a @ v / deg[:, None] - v)
    u = vunc.astype(np.float64).copy()
    for _ in range(color_iter):
        u = 0.5 * u + 0.5 * (a @ u) / deg
    if min_fragment > 0:
        from scipy.sparse.csgraph import connected_components
        _, lab = connected_components(a, directed=False)
        sizes = np.bincount(lab)
        keep_v = sizes[lab] >= min_fragment * len(verts)
        keep_f = keep_v[faces].all(1)
        remap = -np.ones(len(verts), int)
        remap[keep_v] = np.arange(keep_v.sum())
        return v[keep_v], remap[faces[keep_f]], u[keep_v].astype(np.float32)
    return v, faces, u.astype(np.float32)


# --------------------------------------------------------------------- plotly 3D
BG = "#0b1220"
BONE = "rgb(233,225,205)"
CAMERAS = {
    "Front (AP)": dict(eye=dict(x=0.0, y=-2.1, z=0.25), up=dict(x=0, y=0, z=1)),
    "Side (lateral)": dict(eye=dict(x=2.1, y=0.0, z=0.25), up=dict(x=0, y=0, z=1)),
    "Back": dict(eye=dict(x=0.0, y=2.1, z=0.25), up=dict(x=0, y=0, z=1)),
    "Oblique": dict(eye=dict(x=1.4, y=-1.5, z=0.7), up=dict(x=0, y=0, z=1)),
    "Top": dict(eye=dict(x=0.0, y=-0.01, z=2.2), up=dict(x=0, y=1, z=0)),
}
MODES = ["Confidence zones", "Uncertainty heat map", "Bone only"]


def plotly_figure(verts, faces, vunc, th: Thresholds, title="", mode="Confidence zones",
                  camera="Oblique", opacity=1.0, smooth=True, min_fragment=0.0):
    """Rotatable 3D bone. mode: one of MODES."""
    import plotly.graph_objects as go
    if smooth:
        verts, faces, vunc = display_mesh(verts, faces, vunc, min_fragment=min_fragment)
    fig = go.Figure()
    if len(verts):
        # display axes: x = patient right->left, y = anterior->posterior, z = up
        z, y, x = verts[:, 0], verts[:, 1], verts[:, 2]
        common = dict(x=x, y=y, z=-z, i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                      customdata=vunc, opacity=opacity, flatshading=False, name="bone",
                      hovertemplate="surface uncertainty ±%{customdata:.2f} voxels<extra></extra>",
                      lighting=dict(ambient=0.35, diffuse=0.85, specular=0.35, roughness=0.45, fresnel=0.15),
                      lightposition=dict(x=-200, y=-400, z=600))
        if mode == "Bone only":
            fig.add_trace(go.Mesh3d(color=BONE, **common))
        elif mode == "Uncertainty heat map":
            hi = max(th.red * 1.5, th.yellow + 1e-3)
            fig.add_trace(go.Mesh3d(
                intensity=vunc, cmin=0, cmax=hi,
                colorscale=[[0, "rgb(46,160,67)"], [th.yellow / hi, "rgb(46,160,67)"],
                            [(th.yellow + th.red) / 2 / hi, "rgb(240,170,30)"],
                            [th.red / hi, "rgb(215,40,40)"], [1, "rgb(140,10,25)"]],
                colorbar=dict(title=dict(text="uncertainty<br>(voxels)", font=dict(color="#cbd5e1")),
                              tickfont=dict(color="#cbd5e1"), len=0.6, thickness=14, x=0.95),
                **common))
        else:
            rgb, _ = vertex_colors(vunc, th)
            fig.add_trace(go.Mesh3d(vertexcolor=[f"rgb({r},{g},{b})" for r, g, b in rgb], **common))
            for k in (GREEN, YELLOW, RED):  # legend entries
                fig.add_trace(go.Scatter3d(x=[None], y=[None], z=[None], mode="markers",
                                           marker=dict(size=9, color="rgb(%d,%d,%d)" % COLORS[k]),
                                           name=LABELS[k], showlegend=True))
    axis = dict(visible=False, showbackground=False)
    fig.update_layout(
        title=dict(text=title, font=dict(color="#e2e8f0", size=15), x=0.02),
        paper_bgcolor=BG, plot_bgcolor=BG, height=620,
        margin=dict(l=0, r=0, t=36 if title else 0, b=0),
        scene=dict(aspectmode="data", xaxis=axis, yaxis=axis, zaxis=axis, bgcolor=BG,
                   camera=CAMERAS.get(camera, CAMERAS["Oblique"])),
        legend=dict(x=0.02, y=0.96, font=dict(color="#e2e8f0"), bgcolor="rgba(15,23,42,0.6)"),
        uirevision=camera)  # keep the user's rotation while other settings change
    return fig


# ------------------------------------------------------------------ 2D slices
def slice_rgb(prob, std, plane, index, out_size=384, show_unc=True):
    """One slice of the volume as an RGB image: bone probability in grey,
    voxel uncertainty (MC-dropout std) overlaid from yellow to red, outline in cyan."""
    from PIL import Image
    n = prob.shape[0]
    index = int(np.clip(index, 0, n - 1))
    take = {"Coronal (front)": lambda v: v[:, index, :],
            "Sagittal (side)": lambda v: v[:, :, index],
            "Axial (top)": lambda v: v[index, :, :]}[plane]
    p, s = take(prob), take(std)
    rgb = np.repeat((0.12 + 0.8 * p)[..., None], 3, -1)
    if show_unc:
        a = np.clip(s / 0.25, 0, 1)[..., None] * 0.85
        heat = np.stack([np.ones_like(s), np.clip(1.0 - s / 0.25, 0, 1) * 0.75, np.zeros_like(s)], -1)
        rgb = rgb * (1 - a) + heat * a
    edge = (p >= 0.5) & ~ndimage.binary_erosion(p >= 0.5)
    rgb[edge] = (0.2, 0.85, 0.95)
    img = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    return np.asarray(img.resize((out_size, out_size), Image.NEAREST))


def save_ply(path, verts, faces, vunc, th: Thresholds):
    """Binary-free ASCII PLY with RGB + uncertainty, opens in 3D Slicer / MeshLab / PyVista."""
    rgb, _ = vertex_colors(vunc, th)
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(verts)}\nproperty float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\nproperty float uncertainty\n")
        f.write(f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n")
        for (z, y, x), (r, g, b), u in zip(verts, rgb, vunc):
            f.write(f"{x:.3f} {y:.3f} {-z:.3f} {r} {g} {b} {u:.5f}\n")
        for a, b, c in faces:
            f.write(f"3 {a} {b} {c}\n")


def save_nifti(path, vol, voxel_mm=1.0):
    """Save a (Z,Y,X) volume as NIfTI for 3D Slicer (approximate RAS affine)."""
    import nibabel as nib
    data = np.transpose(np.asarray(vol)[::-1, ::-1, ::-1], (2, 1, 0)).astype(np.float32)
    nib.save(nib.Nifti1Image(data, np.diag([voxel_mm] * 3 + [1.0])), str(path))


def show_pyvista(verts, faces, vunc, th: Thresholds):
    """Interactive desktop viewer."""
    import pyvista as pv
    f = np.hstack([np.full((len(faces), 1), 3), faces]).ravel()
    mesh = pv.PolyData(np.c_[verts[:, 2], verts[:, 1], -verts[:, 0]], f)
    rgb, _ = vertex_colors(vunc, th)
    mesh["rgb"] = rgb
    p = pv.Plotter()
    p.add_mesh(mesh, scalars="rgb", rgb=True, smooth_shading=True)
    p.add_legend([(LABELS[k], np.array(COLORS[k]) / 255) for k in (GREEN, YELLOW, RED)])
    p.show()


def save_png(path, img):
    from PIL import Image
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(path)


def render_views(verts, faces, vunc, th: Thresholds, size=380, palette="standard", background="#141415",
                 views=None, distance=1.35):
    """Off-screen PyVista renders of the smoothed, confidence-coloured mesh.
    distance: camera distance in multiples of the mesh's bounding-box diagonal.
    Returns {view name: RGB array}."""
    import pyvista as pv
    if not len(verts):
        return {}
    v, f, u = display_mesh(verts, faces, vunc)
    mesh = pv.PolyData(np.c_[v[:, 2], v[:, 1], -v[:, 0]], np.hstack([np.full((len(f), 1), 3), f]).ravel())
    mesh["rgb"] = vertex_colors(u, th, palette)[0]
    c = np.array(mesh.center)
    r = max(mesh.length, 1)
    views = views or {"front": (0, -1, 0.12), "side": (1, 0, 0.12), "oblique": (0.75, -0.8, 0.45)}
    out = {}
    for name, d in views.items():
        p = pv.Plotter(off_screen=True, window_size=(size, size))
        p.set_background(background)
        p.add_mesh(mesh, scalars="rgb", rgb=True, smooth_shading=True, specular=0.35)
        d = np.array(d, float) / np.linalg.norm(d)
        p.camera_position = [tuple(c + d * r * distance), tuple(c), (0, 0, 1)]
        out[name] = p.screenshot(return_img=True)[..., :3]
        p.close()
    return out


def decimate_for_display(verts, faces, vunc, reduction=0.6):
    """Simplify the smoothed mesh for the browser (quadric decimation that keeps the
    per-vertex uncertainty). Display only: exports, the PDF and all metrics use the
    full-resolution mesh. Roughly 2.5x fewer triangles -> smooth rotation on laptops."""
    if len(faces) < 8000:
        return verts, faces, vunc
    try:
        import pyvista as pv
        import vtk
        vtk.vtkObject.GlobalWarningDisplayOff()
        mesh = pv.PolyData(np.asarray(verts, np.float32),
                           np.hstack([np.full((len(faces), 1), 3), faces]).ravel().astype(np.int64))
        mesh.point_data["u"] = np.asarray(vunc, np.float32)
        d = mesh.decimate(reduction, enable_all_attribute_error=True, scalars=True, volume_preservation=True)
        d = d.triangulate()
        f = d.faces.reshape(-1, 4)[:, 1:]
        return np.asarray(d.points), f, np.asarray(d.point_data["u"])
    except Exception:
        return verts, faces, vunc
