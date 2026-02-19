"""
viz.py
------
Plotly-based 3D visualisation: sphere grid, camera positions,
view-direction arrows, selected highlights, optional pointcloud.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import List, Optional

import numpy as np
import plotly.graph_objects as go

from io_utils import CameraInfo

# Distinct colours for up to 4 object points
_POINT_COLORS = ["gold", "deepskyblue", "lime", "orangered"]

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Sphere grid
# ---------------------------------------------------------------------------

def _sphere_surface(
    radius: float = 1.0,
    n_lat: int = 19,
    n_lon: int = 37,
) -> go.Surface:
    """Return a Plotly Surface trace for a unit sphere (cosmetic only)."""
    lat = np.linspace(-math.pi / 2, math.pi / 2, n_lat)
    lon = np.linspace(0, 2 * math.pi, n_lon)
    Lon, Lat = np.meshgrid(lon, lat)
    x = radius * np.cos(Lat) * np.cos(Lon)
    y = radius * np.sin(Lat)
    z = radius * np.cos(Lat) * np.sin(Lon)
    return go.Surface(
        x=x, y=y, z=z,
        colorscale=[[0, "rgba(0,0,0,0.25)"], [1, "rgba(0,0,0,0.25)"]],
        showscale=False,
        opacity=0.35,
        hoverinfo="skip",
        name="Sphere",
    )


def _grid_lines(
    O: np.ndarray,
    radius: float,
    grid_deg: float = 15.0,
) -> List[go.Scatter3d]:
    """Return Scatter3d traces for lat/lon grid lines on the sphere."""
    traces = []
    grid_rad = math.radians(grid_deg)

    # Longitude lines (constant azimuth, vary elevation)
    for theta in np.arange(0, 2 * math.pi, grid_rad):
        phi_vals = np.linspace(-math.pi / 2, math.pi / 2, 60)
        x = O[0] + radius * np.cos(phi_vals) * np.cos(theta)
        y = O[1] + radius * np.sin(phi_vals)
        z = O[2] + radius * np.cos(phi_vals) * np.sin(theta)
        traces.append(go.Scatter3d(
            x=x, y=y, z=z,
            mode="lines",
            line=dict(color="rgba(0,0,0,0.4)", width=1),
            hoverinfo="skip", showlegend=False,
        ))

    # Latitude lines (constant elevation, vary azimuth)
    for phi in np.arange(-math.pi / 2, math.pi / 2 + grid_rad, grid_rad):
        theta_vals = np.linspace(0, 2 * math.pi, 120)
        x = O[0] + radius * np.cos(phi) * np.cos(theta_vals)
        y = O[1] + radius * np.sin(phi) * np.ones_like(theta_vals)
        z = O[2] + radius * np.cos(phi) * np.sin(theta_vals)
        traces.append(go.Scatter3d(
            x=x, y=y, z=z,
            mode="lines",
            line=dict(color="rgba(0,0,0,0.4)", width=1),
            hoverinfo="skip", showlegend=False,
        ))

    return traces


# ---------------------------------------------------------------------------
# Camera traces
# ---------------------------------------------------------------------------

def _camera_traces(
    all_cameras: List[CameraInfo],
    selected: List[CameraInfo],
    O: np.ndarray,
    show_arrows: bool = True,
    arrow_length_frac: float = 0.12,
) -> List[go.BaseTraceType]:
    """Build Scatter3d / Cone traces for cameras."""
    selected_names = {c.image_name for c in selected}

    unsel = [c for c in all_cameras if c.image_name not in selected_names]
    sel = [c for c in all_cameras if c.image_name in selected_names]

    traces = []

    # Unselected cameras
    if unsel:
        cx = [c.C[0] for c in unsel]
        cy = [c.C[1] for c in unsel]
        cz = [c.C[2] for c in unsel]
        texts = [
            f"{c.image_name}<br>θ={math.degrees(c.theta):.1f}° φ={math.degrees(c.phi):.1f}°<br>r={c.r:.2f}"
            for c in unsel
        ]
        traces.append(go.Scatter3d(
            x=cx, y=cy, z=cz,
            mode="markers",
            marker=dict(size=3, color="rgba(0,200,80,0.7)", symbol="circle"),
            text=texts,
            hovertemplate="%{text}<extra>unselected</extra>",
            name="All cameras",
        ))

    # Selected cameras
    if sel:
        cx = [c.C[0] for c in sel]
        cy = [c.C[1] for c in sel]
        cz = [c.C[2] for c in sel]
        ranks = {c.image_name: i + 1 for i, c in enumerate(selected)}
        texts = [
            f"#{ranks[c.image_name]} {c.image_name}<br>θ={math.degrees(c.theta):.1f}° φ={math.degrees(c.phi):.1f}°<br>r={c.r:.2f}"
            for c in sel
        ]
        traces.append(go.Scatter3d(
            x=cx, y=cy, z=cz,
            mode="markers+text",
            marker=dict(size=7, color="crimson", symbol="circle",
                        line=dict(color="black", width=1)),
            text=[f"#{ranks[c.image_name]}" for c in sel],
            textposition="top center",
            textfont=dict(size=9, color="crimson"),
            hovertext=texts,
            hovertemplate="%{hovertext}<extra>selected</extra>",
            name="Selected cameras",
        ))

        # View direction arrows (Cone traces)
        if show_arrows:
            # Compute look direction (third row of R is -z of cam in world)
            arrow_pts = []
            for c in sel:
                look = c.view_direction_world()
                look = look / (np.linalg.norm(look) + 1e-9)
                # Place arrow at camera, pointing toward O roughly
                mean_r = np.mean([cam.r for cam in all_cameras]) if all_cameras else 1.0
                scale = mean_r * arrow_length_frac
                arrow_pts.append((c.C, look * scale))

            ux = [ap[1][0] for ap in arrow_pts]
            uy = [ap[1][1] for ap in arrow_pts]
            uz = [ap[1][2] for ap in arrow_pts]
            ax = [ap[0][0] for ap in arrow_pts]
            ay = [ap[0][1] for ap in arrow_pts]
            az = [ap[0][2] for ap in arrow_pts]

            traces.append(go.Cone(
                x=ax, y=ay, z=az,
                u=ux, v=uy, w=uz,
                sizemode="absolute",
                sizeref=max(0.01, np.mean([np.linalg.norm(a[1]) for a in arrow_pts])),
                colorscale=[[0, "rgba(220,60,60,0.7)"], [1, "rgba(220,60,60,0.7)"]],
                showscale=False,
                hoverinfo="skip",
                name="View directions",
            ))

    # Lines from O to selected cameras
    if sel:
        line_x, line_y, line_z = [], [], []
        for c in sel:
            line_x += [O[0], c.C[0], None]
            line_y += [O[1], c.C[1], None]
            line_z += [O[2], c.C[2], None]
        traces.append(go.Scatter3d(
            x=line_x, y=line_y, z=line_z,
            mode="lines",
            line=dict(color="rgba(200,80,80,0.3)", width=1),
            hoverinfo="skip",
            showlegend=False,
        ))

    return traces


# ---------------------------------------------------------------------------
# Pointcloud trace
# ---------------------------------------------------------------------------

def _pointcloud_trace(pts: np.ndarray, max_show: int = 30_000) -> go.Scatter3d:
    """Return a Scatter3d for a subsampled pointcloud."""
    rng = np.random.default_rng(99)
    if len(pts) > max_show:
        idx = rng.choice(len(pts), max_show, replace=False)
        pts = pts[idx]
    return go.Scatter3d(
        x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
        mode="markers",
        marker=dict(size=1, color=pts[:, 2],
                    colorscale="Viridis", opacity=0.4),
        hoverinfo="skip",
        name="Pointcloud",
    )


# ---------------------------------------------------------------------------
# Object point(s)
# ---------------------------------------------------------------------------

def _object_trace(O: np.ndarray) -> go.Scatter3d:
    """Single-point backward-compat wrapper."""
    return _object_traces([O])[0]


def _object_traces(points: List[np.ndarray]) -> List[go.Scatter3d]:
    """Return one Scatter3d trace per object point, colour-coded."""
    traces = []
    single = len(points) == 1
    for k, P in enumerate(points):
        label = "O" if single else f"P{k}"
        color = _POINT_COLORS[k % len(_POINT_COLORS)]
        traces.append(go.Scatter3d(
            x=[P[0]], y=[P[1]], z=[P[2]],
            mode="markers+text",
            marker=dict(size=10, color=color, symbol="diamond",
                        line=dict(color="black", width=1)),
            text=[label],
            textposition="top center",
            textfont=dict(size=12, color="black"),
            hovertemplate=(
                f"{label}<br>({P[0]:.3f}, {P[1]:.3f}, {P[2]:.3f})<extra></extra>"
            ),
            name=f"Object {label}",
        ))
    return traces


# ---------------------------------------------------------------------------
# Main build function
# ---------------------------------------------------------------------------

def build_sphere_plot(
    all_cameras: List[CameraInfo],
    selected: List[CameraInfo],
    O: np.ndarray,
    grid_deg: float = 15.0,
    pointcloud: Optional[np.ndarray] = None,
    show_arrows: bool = True,
    title: str = "Spherical Camera Coverage",
    object_points: Optional[List[np.ndarray]] = None,
) -> go.Figure:
    """Assemble the complete Plotly 3D figure.

    Parameters
    ----------
    object_points : list of np.ndarray, optional
        All M world-space object points.  When provided, each point is shown
        with a distinct colour and label (P0, P1, …).  Falls back to showing
        only O (single gold diamond) when None.
    """
    if not all_cameras:
        raise ValueError("No cameras to visualise.")

    # Sphere centred on first / primary point
    radii = [c.r for c in all_cameras if c.r > 0]
    sphere_r = float(np.median(radii)) if radii else 1.0

    traces: list = []

    # Sphere surface (cosmetic)
    surf = _sphere_surface(radius=sphere_r, n_lat=19, n_lon=37)
    surf.x = surf.x + O[0]
    surf.y = surf.y + O[1]
    surf.z = surf.z + O[2]
    traces.append(surf)

    # Grid lines (around primary point)
    traces.extend(_grid_lines(O, sphere_r, grid_deg))

    # Pointcloud (optional)
    if pointcloud is not None and len(pointcloud) > 0:
        traces.append(_pointcloud_trace(pointcloud))

    # Object point(s)
    pts_to_show = object_points if object_points else [O]
    traces.extend(_object_traces(pts_to_show))

    # Cameras
    traces.extend(_camera_traces(all_cameras, selected, O, show_arrows=show_arrows))

    # Layout
    n_sel = len(selected)
    n_all = len(all_cameras)
    fig = go.Figure(data=traces)
    fig.update_layout(
        title=dict(
            text=f"{title}<br><sup>{n_sel} selected / {n_all} total cameras</sup>",
            x=0.5,
        ),
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            aspectmode="data",
            bgcolor="rgb(10,10,30)",
        ),
        legend=dict(
            x=0.01, y=0.99,
            bgcolor="rgba(255,255,255,0.1)",
            bordercolor="black",
            borderwidth=1,
            font=dict(color="black"),
        ),
        paper_bgcolor="rgb(10,10,30)",
        font=dict(color="black"),
        margin=dict(l=0, r=0, b=0, t=60),
    )
    return fig


def save_figure(fig: go.Figure, out_path: Path) -> None:
    """Save figure as self-contained HTML (no gallery)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_path), include_plotlyjs="cdn", full_html=True)
    logger.info("Saved sphere plot -> %s", out_path)


# ---------------------------------------------------------------------------
# Image gallery helpers
# ---------------------------------------------------------------------------

def _thumb_src(image_path: Path, thumb_width: int = 320) -> str:
    """
    Return an <img src> value for image_path.
    Tries Pillow first (embedded base64 JPEG thumbnail).
    Falls back to a file:// URI so the browser loads the original.
    """
    try:
        from PIL import Image as PILImage
        import base64, io as _io
        img = PILImage.open(image_path)
        w, h = img.size
        new_h = max(1, int(h * thumb_width / w))
        img = img.resize((thumb_width, new_h), PILImage.LANCZOS)
        buf = _io.BytesIO()
        img.save(buf, format="JPEG", quality=78)
        b64 = base64.b64encode(buf.getvalue()).decode()
        return f"data:image/jpeg;base64,{b64}"
    except Exception:
        # Fallback: absolute file URI (works when HTML is opened locally)
        return image_path.as_uri()


def _gallery_html(selected: List[CameraInfo], thumb_width: int = 320) -> str:
    """Build the HTML string for the image-gallery section."""
    cards = []
    for rank, cam in enumerate(selected, 1):
        if cam.image_path is None or not cam.image_path.exists():
            continue

        src      = _thumb_src(cam.image_path, thumb_width)
        file_uri = cam.image_path.as_uri()
        az_deg   = math.degrees(cam.theta)
        el_deg   = math.degrees(cam.phi)

        card = f"""
        <div class="card">
          <a href="{file_uri}" target="_blank" title="Open full image">
            <div class="rank-badge">#{rank}</div>
            <img src="{src}" alt="{cam.image_name}" loading="lazy">
          </a>
          <div class="meta">
            <div class="imgname">{cam.image_name}</div>
            <div class="stats">
              r&nbsp;=&nbsp;{cam.r:.1f}&nbsp;m
              &nbsp;&bull;&nbsp;
              az&nbsp;=&nbsp;{az_deg:.1f}&deg;
              &nbsp;&bull;&nbsp;
              el&nbsp;=&nbsp;{el_deg:.1f}&deg;
              &nbsp;&bull;&nbsp;
              off-axis&nbsp;=&nbsp;{cam.off_axis_deg:.1f}&deg;
            </div>
          </div>
        </div>"""
        cards.append(card)

    if not cards:
        return "<p style='color:#aaa;padding:20px'>No local image files to display.</p>"

    return "\n".join(cards)


def save_figure_with_gallery(
    fig: go.Figure,
    selected: List[CameraInfo],
    out_path: Path,
    thumb_width: int = 320,
) -> None:
    """
    Save the Plotly sphere plot + a scrollable image gallery into one HTML file.

    Layout
    ------
    ┌──────────────────────────────┐
    │   Interactive 3-D sphere     │  65 vh
    └──────────────────────────────┘
    ┌──────────────────────────────┐
    │  Selected Images  (gallery)  │  scrollable
    └──────────────────────────────┘

    Image thumbnails are embedded as base64 JPEG (needs Pillow).
    Without Pillow they fall back to file:// URIs — works when the HTML
    is opened from the local disk.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Plotly renders into a div; we set its height via CSS
    plot_div = fig.to_html(
        full_html=False,
        include_plotlyjs="cdn",
        default_height="65vh",
    )

    n_with_img = sum(1 for c in selected if c.image_path and c.image_path.exists())
    logger.info("Building image gallery (%d/%d images have local files) ...",
                n_with_img, len(selected))
    gallery = _gallery_html(selected, thumb_width)

    css = """
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
        background: #12121f;
        color: #e0e0e0;
        font-family: 'Segoe UI', Arial, sans-serif;
    }
    #plot-wrap {
        width: 100%;
        height: 65vh;
        min-height: 400px;
    }
    #plot-wrap > div { height: 100% !important; }
    #gallery-section {
        background: #1a1a2e;
        padding: 18px 24px 32px;
    }
    #gallery-section h2 {
        font-size: 1.1rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #a0c4ff;
        margin-bottom: 16px;
        padding-bottom: 8px;
        border-bottom: 1px solid #2a2a4a;
    }
    #gallery-grid {
        display: flex;
        flex-wrap: wrap;
        gap: 14px;
    }
    .card {
        background: #0d0d1f;
        border: 1px solid #2a2a4a;
        border-radius: 8px;
        overflow: hidden;
        width: """ + str(thumb_width) + """px;
        transition: transform 0.15s, box-shadow 0.15s;
        position: relative;
    }
    .card:hover {
        transform: translateY(-3px);
        box-shadow: 0 6px 20px rgba(0,0,0,0.6);
    }
    .rank-badge {
        position: absolute;
        top: 8px; left: 8px;
        background: rgba(220,30,60,0.88);
        color: #fff;
        font-weight: bold;
        font-size: 0.85rem;
        padding: 2px 8px;
        border-radius: 4px;
        pointer-events: none;
    }
    .card img {
        width: 100%;
        display: block;
        object-fit: cover;
    }
    .meta {
        padding: 8px 10px 10px;
    }
    .imgname {
        font-size: 0.72rem;
        color: #88aacc;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        margin-bottom: 4px;
    }
    .stats {
        font-size: 0.70rem;
        color: #99aabb;
        line-height: 1.5;
    }
    """

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Spherical Camera Coverage</title>
  <style>{css}</style>
</head>
<body>
  <div id="plot-wrap">
    {plot_div}
  </div>
  <div id="gallery-section">
    <h2>Selected Images &mdash; {len(selected)} cameras</h2>
    <div id="gallery-grid">
      {gallery}
    </div>
  </div>
</body>
</html>"""

    out_path.write_text(html, encoding="utf-8")
    logger.info("Saved sphere plot + gallery -> %s", out_path)
