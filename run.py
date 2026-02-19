"""
run.py  –  Image Selection via Spherical Coverage
==================================================
Main entry-point. Run with --help for usage.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

# ---------------------------------------------------------------------------
# Logging setup (before imports that might emit warnings)
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stderr,
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Local module imports
# ---------------------------------------------------------------------------

from io_utils import CameraInfo, load_cameras, load_laz_subsample, load_object_points
from selection import compute_scores, select_images
from viz import build_sphere_plot, save_figure, save_figure_with_gallery


# ---------------------------------------------------------------------------
# Pipeline API  (importable, no side-effects)
# ---------------------------------------------------------------------------

def select_images_for_object(
    camera_file: Path,
    object_points: List[np.ndarray],
    X: int,
    *,
    images_dir: Optional[Path] = None,
    all_cameras: bool = False,
    camera_fmt: str = "auto",
    require_accurate: bool = True,
    grid_deg: float = 30.0,
    lambda_dist: float = 1.0,
    alpha_redundancy: float = 1.0,
    alpha_offaxis: float = 0.5,
    beta: float = 1.0,
    T_views: int = 3,
    B_bins: int = 4,
    max_off_axis_deg: float = 70.0,
    max_far_percentile: float = 0.9,
    margin_frac: float = 0.02,
    visibility_check: bool = True,
    fov_extend: bool = False,
    seed: int = 42,
) -> List[str]:
    """
    Select X images with diverse spherical coverage of M 3-D object points.

    Designed for use inside a larger pipeline: no files are written, no plots
    are produced, no console summaries are printed.  Logging (INFO level) is
    still emitted so progress is visible in the caller's log stream.

    Parameters
    ----------
    camera_file : Path
        Camera pose file (.xml ContextCapture, .json, or COLMAP directory).
    object_points : list of np.ndarray shape (3,)
        1–4 world-space points to observe (same CRS as camera poses).
    X : int
        Number of images to select.
    images_dir : Path, optional
        Directory of image files.  Only cameras with a matching file are
        considered unless *all_cameras* is True.
    all_cameras : bool
        Use every pose in the camera file regardless of local image files.
    camera_fmt : str
        'auto' | 'xml' | 'json' | 'colmap'
    require_accurate : bool
        XML only: skip poses flagged Accurate=false (default True).
    grid_deg : float
        Sphere-grid cell size in degrees (default 30).
    lambda_dist : float
        Weight for distance score in utility (default 1.0).
    alpha_redundancy : float
        Weight for redundancy penalty (default 1.0).
    alpha_offaxis : float
        Soft penalty weight for off-axis angle (default 0.5).
    beta : float
        Weight for bin-diversity gain (default 1.0).
    T_views : int
        Minimum views required per object point (default 3).
    B_bins : int
        Minimum distinct viewing bins per object point (default 4).
    max_off_axis_deg : float
        Hard cutoff: discard cameras where any point is > this angle from the
        optical axis (fallback when no intrinsics K, default 70).
    max_far_percentile : float
        Cap distance score at this percentile (default 0.9).
    margin_frac : float
        Border exclusion margin for in-frame check (default 0.02).
    visibility_check : bool
        When False, skip rotation-based visibility filter entirely.
    fov_extend : bool
        Let each camera cover its 8-connected grid neighbours.
    seed : int
        Random seed for tie-breaking (default 42).

    Returns
    -------
    list of str
        Image file names (basenames) of the selected cameras, in selection
        order (best first).  Use *images_dir* to resolve full paths.
    """
    # Load cameras
    cameras = load_cameras(
        camera_file=Path(camera_file),
        images_dir=images_dir,
        fmt=camera_fmt,
        require_accurate=require_accurate,
    )
    if not cameras:
        logger.warning("select_images_for_object: no cameras loaded from %s", camera_file)
        return []

    # Candidate pool
    if all_cameras:
        candidates = cameras
    else:
        candidates = [c for c in cameras if c.image_path is not None]
        if not candidates:
            logger.warning(
                "select_images_for_object: no cameras matched local files in %s", images_dir
            )
            return []

    # Per-point spherical coordinates + visibility
    for cam in candidates:
        cam.compute_all_points(
            object_points,
            grid_deg=grid_deg,
            margin_frac=margin_frac,
            check_visibility=visibility_check,
        )

    # Greedy selection
    n_select = min(X, len(candidates))
    selected = select_images(
        cameras=candidates,
        X=n_select,
        grid_deg=grid_deg,
        lambda_dist=lambda_dist,
        alpha_redundancy=alpha_redundancy,
        alpha_offaxis=alpha_offaxis if visibility_check else 0.0,
        max_off_axis_deg=max_off_axis_deg if visibility_check else 180.0,
        max_far_percentile=max_far_percentile,
        fov_extend=fov_extend,
        seed=seed,
        object_points=object_points,
        T=T_views,
        B=B_bins,
        beta=beta,
    )

    return [cam.image_name for cam in selected]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run.py",
        description="Select X images that give diverse spherical coverage of a 3D object.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=r"""
Examples
--------
# ContextCapture XML (auto-detected), UTM coordinates, single point
python run.py \
  --images_dir "C:\photos" \
  --camera_file "C:\cameras.xml" \
  --O "691360,3595422,100" \
  --X 20 \
  --out_dir ./output

# Multiple object points via JSON file
python run.py \
  --images_dir "C:\photos" \
  --camera_file "C:\cameras.xml" \
  --object_points_file points.json \
  --X 20 \
  --T_views 3 --B_bins 4 \
  --out_dir ./output

# Use ALL cameras from XML for selection (even those without local files)
python run.py \
  --camera_file "C:\cameras.xml" \
  --O "691360,3595422,100" \
  --X 30 \
  --all_cameras \
  --out_dir ./output

# JSON cameras, finer grid, stronger distance weight
python run.py \
  --images_dir ./images \
  --camera_file cameras.json \
  --O "0,0,0" \
  --X 15 \
  --grid_deg 10 \
  --lambda_dist 0.5 \
  --out_dir ./output

# COLMAP text export (directory with cameras.txt + images.txt)
python run.py \
  --images_dir ./images \
  --camera_file ./colmap/sparse/0 \
  --O "0,0,0" \
  --X 30 \
  --camera_fmt colmap \
  --out_dir ./output

Object-points file format (JSON):
  [[x1,y1,z1], [x2,y2,z2]]            # array of arrays
  [{"x":…,"y":…,"z":…}, …]            # array of dicts
  {"points": [[x1,y1,z1], …]}          # dict with "points" key

Object-points file format (CSV):
  x,y,z
  691360,3595422,100
  691400,3595450,110

Tip  (ContextCapture / UTM):
  The object centre --O must be in the same coordinate system as the XML poses
  (UTM metres by default for ContextCapture exports, e.g. "691360,3595422,100").
  You can read the approximate scene centre from the <Center> values in the XML.
""",
    )

    # --- Required ---
    p.add_argument("--camera_file", required=False, type=Path,default=r"C:\Users\Shay\Downloads\for _shay\cameras.xml",
                   help="Camera pose file: .xml (ContextCapture), .json, or COLMAP directory.")
    p.add_argument("--O", required=False, type=str,default="691362.555481,3595430.217255,92.081093",
                   help='3D object centre "Ox,Oy,Oz" in world coords (same CRS as poses). '
                        'Ignored when --object_points_file is supplied.')
    p.add_argument("--X", required=False, type=int,default= 20,
                   help="Number of images to select.")
    p.add_argument("--out_dir", required=False, type=Path,default= r"C:\Users\Shay\Downloads\for _shay\image_selection_results",
                   help="Output directory.")

    # --- Optional ---
    p.add_argument("--object_points_file", type=Path, default=r"C:\OneDrive\OneDrive - Arbel\Work\Code\Image_Selection\input_points.csv",
                   help="JSON or CSV file with 1–4 world-space object points. "
                        "When provided --O is ignored.")
    p.add_argument("--images_dir", type=Path, default=r"C:\Users\Shay\Downloads\for _shay\photos",
                   help="Directory of local image files (used to resolve paths and filter "
                        "candidates; required unless --all_cameras is set).")
    p.add_argument("--laz_dir", type=Path, default=None,
                   help="Directory of LAZ/LAS pointcloud files for visualisation (optional).")
    p.add_argument("--camera_fmt", choices=["auto", "xml", "json", "colmap"], default="auto",
                   help="Camera file format (default: auto-detect from extension).")
    p.add_argument("--all_cameras", action="store_true",
                   help="Run selection on ALL cameras from the file, not just those whose "
                        "image file was found in --images_dir.  Useful for planning which "
                        "images to acquire.")
    p.add_argument("--no_require_accurate", action="store_true",
                   help="XML only: also include poses flagged as Accurate=false.")
    p.add_argument("--grid_deg", type=float, default=60.0,
                   help="Sphere grid cell size in degrees (default: 30).")
    p.add_argument("--lambda_dist", type=float, default=0.5,
                   help="Weight for distance score in utility function (default: 1).")
    p.add_argument("--alpha_redundancy", type=float, default=1.0,
                   help="Weight for redundancy penalty (default: 1.0).")
    p.add_argument("--beta", type=float, default=1.0,
                   help="Weight for bin-diversity gain in utility (default: 1.0).")
    p.add_argument("--T_views", type=int, default=3,
                   help="Minimum views required per object point (default: 3). "
                        "Coverage bridge adds images until each point has ≥ T views.")
    p.add_argument("--B_bins", type=int, default=4,
                   help="Minimum distinct viewing bins per object point (default: 4). "
                        "Bin gain is suppressed once a point has ≥ B bins covered.")
    p.add_argument("--max_far_percentile", type=float, default=0.9,
                   help="Cap distance score at this percentile of distances (default: 0.9).")
    p.add_argument("--max_off_axis_deg", type=float, default=70.0,
                   help="Hard cutoff: discard cameras where the object centre is further than "
                        "this angle from the optical axis (default: 70).")
    p.add_argument("--alpha_offaxis", type=float, default=0.5,
                   help="Soft penalty weight for off-axis angle in utility (default: 0.5).")
    p.add_argument("--margin_frac", type=float, default=0.02,
                   help="Fraction of image dimensions to use as an exclusion margin "
                        "when checking if O projects within pixel bounds (default: 0.02).")
    p.add_argument("--no_visibility_check", action="store_true",
                   help="Skip rotation-based visibility/off-axis filter entirely.")
    p.add_argument("--fov_extend", action="store_true",
                   help="Model FOV: let each camera cover its 8-connected grid neighbours.")
    p.add_argument("--no_arrows", action="store_true",
                   help="Omit view-direction arrows from the 3D plot.")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed for tie-breaking (default: 42).")
    p.add_argument("--max_laz_points", type=int, default=50_000,
                   help="Max pointcloud points to load/show (default: 50000).")
    p.add_argument("--verbose", "-v", action="store_true",
                   help="Enable debug logging.")
    return p


def parse_O(s: str) -> np.ndarray:
    try:
        parts = [float(x.strip()) for x in s.split(",")]
        if len(parts) != 3:
            raise ValueError
        return np.array(parts)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--O must be 'Ox,Oy,Oz' as three floats, got: {s!r}"
        )


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------

def _cam_to_dict(cam: CameraInfo, M: int = 1) -> dict:
    d: Dict[str, Any] = {
        "image_name": cam.image_name,
        "image_path": str(cam.image_path) if cam.image_path else None,
        "available_locally": cam.image_path is not None,
        "C": cam.C.tolist(),
        "R": cam.R.tolist(),
        "K": cam.K.tolist() if cam.K is not None else None,
        "r": round(cam.r, 6),
        "theta_deg": round(math.degrees(cam.theta), 4),
        "phi_deg": round(math.degrees(cam.phi), 4),
        "theta_bin": cam.theta_bin,
        "phi_bin": cam.phi_bin,
        "off_axis_deg": round(cam.off_axis_deg, 2),
        "visible": cam.visible,
    }
    # Per-point fields (when M > 1 or per-point data is present)
    if M > 1 or cam.point_visible:
        m = len(cam.point_visible) if cam.point_visible else 0
        d["visible_points"] = [k for k in range(m) if cam.point_visible[k]]
        d["bins_per_point"] = {
            str(k): [cam.point_theta_bin[k], cam.point_phi_bin[k]]
            for k in range(m)
            if cam.point_visible[k]
        }
    return d


def save_selected_json(
    selected: List[CameraInfo],
    scores: Dict[str, Any],
    out_path: Path,
    M: int = 1,
) -> None:
    payload = {
        "summary": scores,
        "selected": [_cam_to_dict(c, M) for c in selected],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    logger.info("Saved selected_images.json → %s", out_path)


def save_summary_csv(
    selected: List[CameraInfo],
    scores: Dict[str, Any],
    out_path: Path,
    M: int = 1,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Base columns (always present)
    fieldnames = [
        "rank", "image_name", "available_locally",
        "C_x", "C_y", "C_z", "r",
        "theta_deg", "phi_deg", "theta_bin", "phi_bin",
    ]
    # Per-point columns
    for k in range(M):
        fieldnames += [
            f"P{k}_visible",
            f"P{k}_r",
            f"P{k}_theta_deg",
            f"P{k}_phi_deg",
            f"P{k}_theta_bin",
            f"P{k}_phi_bin",
        ]

    rows = []
    for rank, cam in enumerate(selected, 1):
        row: Dict[str, Any] = {
            "rank": rank,
            "image_name": cam.image_name,
            "available_locally": cam.image_path is not None,
            "C_x": cam.C[0], "C_y": cam.C[1], "C_z": cam.C[2],
            "r": cam.r,
            "theta_deg": math.degrees(cam.theta),
            "phi_deg": math.degrees(cam.phi),
            "theta_bin": cam.theta_bin,
            "phi_bin": cam.phi_bin,
        }
        for k in range(M):
            if k < len(cam.point_visible):
                row[f"P{k}_visible"]   = cam.point_visible[k]
                row[f"P{k}_r"]         = round(cam.point_r[k], 4)
                row[f"P{k}_theta_deg"] = round(math.degrees(cam.point_theta[k]), 4)
                row[f"P{k}_phi_deg"]   = round(math.degrees(cam.point_phi[k]), 4)
                row[f"P{k}_theta_bin"] = cam.point_theta_bin[k]
                row[f"P{k}_phi_bin"]   = cam.point_phi_bin[k]
            else:
                row[f"P{k}_visible"]   = ""
                row[f"P{k}_r"]         = ""
                row[f"P{k}_theta_deg"] = ""
                row[f"P{k}_phi_deg"]   = ""
                row[f"P{k}_theta_bin"] = ""
                row[f"P{k}_phi_bin"]   = ""
        rows.append(row)

    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Saved summary.csv -> %s", out_path)

    # Console summary
    print("\n" + "=" * 60)
    print("  SELECTION SUMMARY")
    print("=" * 60)
    for k, v in scores.items():
        if k == "per_point_coverage":
            print(f"  {'per_point_coverage':<35s}:")
            for pk, pv in v.items():
                print(f"    Point {pk}: {pv}")
        elif isinstance(v, float):
            print(f"  {k:<35s}: {v:.4f}")
        else:
            print(f"  {k:<35s}: {v}")
    n_avail = sum(1 for c in selected if c.image_path is not None)
    print(f"\n  Selected {len(selected)} images  ({n_avail} available locally):")
    for rank, cam in enumerate(selected, 1):
        flag = "" if cam.image_path else "  [not on disk]"
        print(f"    #{rank:02d}  {cam.image_name:<42s}  "
              f"r={cam.r:.1f}  az={math.degrees(cam.theta):.0f}deg  "
              f"el={math.degrees(cam.phi):.0f}deg{flag}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: Optional[list] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Validate
    if not args.all_cameras and args.images_dir is None:
        parser.error(
            "--images_dir is required unless --all_cameras is set.\n"
            "  Use --all_cameras to select from ALL poses in the camera file "
            "(useful when planning which images to acquire)."
        )

    # ------------------------------------------------------------------
    # Resolve object points
    # ------------------------------------------------------------------
    if args.object_points_file is not None:
        try:
            object_points = load_object_points(args.object_points_file)
        except (FileNotFoundError, ValueError) as exc:
            logger.error("Failed to load object points: %s", exc)
            return 1
        logger.info("Using %d object point(s) from %s", len(object_points), args.object_points_file)
    else:
        try:
            O_single = parse_O(args.O)
        except argparse.ArgumentTypeError as exc:
            parser.error(str(exc))
        object_points = [O_single]
        logger.info("Object centre O = [%.3f, %.3f, %.3f]", *O_single)

    M = len(object_points)
    # Primary point for visualization sphere / grid (first point)
    O = object_points[0]

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load cameras
    # ------------------------------------------------------------------
    logger.info("Loading cameras from: %s", args.camera_file)
    try:
        all_cameras = load_cameras(
            camera_file=args.camera_file,
            images_dir=args.images_dir,
            fmt=args.camera_fmt,
            require_accurate=not args.no_require_accurate,
        )
    except FileNotFoundError as exc:
        logger.error("Camera file not found: %s", exc)
        return 1
    except ValueError as exc:
        logger.error("Camera file error: %s", exc)
        return 1

    if not all_cameras:
        logger.error(
            "No cameras loaded.  Check --camera_file, --camera_fmt, and --images_dir."
        )
        return 1

    logger.info("Total cameras with valid pose: %d", len(all_cameras))

    # ------------------------------------------------------------------
    # 2. Filter to candidate pool
    # ------------------------------------------------------------------
    if args.all_cameras:
        candidates = all_cameras
        logger.info("Using all %d cameras as candidates (--all_cameras).", len(candidates))
    else:
        candidates = [c for c in all_cameras if c.image_path is not None]
        n_missing = len(all_cameras) - len(candidates)
        if n_missing:
            logger.info(
                "Filtered to %d cameras with local image files  "
                "(%d poses have no matching file in --images_dir).",
                len(candidates), n_missing,
            )
        if not candidates:
            logger.error(
                "No cameras have matching image files in %s.\n"
                "  Either fix --images_dir, or pass --all_cameras to ignore file matching.",
                args.images_dir,
            )
            return 1

    # ------------------------------------------------------------------
    # 3. Compute per-point spherical coordinates + visibility
    # ------------------------------------------------------------------
    logger.info(
        "Computing spherical coordinates (grid %g°) for %d object point(s) …",
        args.grid_deg, M,
    )
    check_vis = not args.no_visibility_check
    for cam in candidates:
        cam.compute_all_points(
            object_points,
            grid_deg=args.grid_deg,
            margin_frac=args.margin_frac,
            check_visibility=check_vis,
        )

    zero_r = [c for c in candidates if c.r < 1e-6]
    if zero_r:
        logger.warning(
            "%d cameras are essentially at the primary point (r~0) – "
            "check your --O or --object_points_file coordinates.",
            len(zero_r),
        )

    # Sanity-check: distance range and visibility stats
    radii = [c.r for c in candidates]
    logger.info(
        "Distance to primary point: min=%.1f  median=%.1f  max=%.1f",
        min(radii), float(np.median(radii)), max(radii),
    )
    if check_vis:
        for k in range(M):
            n_vis     = sum(1 for c in candidates if k < len(c.point_visible) and c.point_visible[k])
            n_inframe = sum(1 for c in candidates if k < len(c.point_in_frame) and c.point_in_frame[k])
            has_K     = any(c.K is not None and c.width > 0 for c in candidates)
            check_type = "pixel-projection" if has_K else "off-axis-angle fallback"
            logger.info(
                "  P%d (%s): %d/%d cameras have point in front of sensor; "
                "%d pass in-frame check.",
                k, check_type, n_vis, len(candidates), n_inframe,
            )

    # ------------------------------------------------------------------
    # 4. Load pointcloud (optional)
    # ------------------------------------------------------------------
    pointcloud: Optional[np.ndarray] = None
    if args.laz_dir is not None:
        logger.info("Loading pointcloud from %s …", args.laz_dir)
        pointcloud = load_laz_subsample(
            laz_dir=args.laz_dir,
            max_points=args.max_laz_points,
            seed=args.seed,
        )

    # ------------------------------------------------------------------
    # 5. Greedy selection
    # ------------------------------------------------------------------
    n_select = min(args.X, len(candidates))
    if n_select < args.X:
        logger.warning(
            "Only %d candidates available; requested %d. Selecting all.",
            len(candidates), args.X,
        )
    logger.info(
        "Selecting %d images (M=%d pts, T=%d, B=%d, β=%.2f, λ=%.2f, α=%.2f) …",
        n_select, M, args.T_views, args.B_bins, args.beta,
        args.lambda_dist, args.alpha_redundancy,
    )

    selected = select_images(
        cameras=candidates,
        X=n_select,
        grid_deg=args.grid_deg,
        lambda_dist=args.lambda_dist,
        alpha_redundancy=args.alpha_redundancy,
        alpha_offaxis=args.alpha_offaxis if check_vis else 0.0,
        max_off_axis_deg=args.max_off_axis_deg if check_vis else 180.0,
        max_far_percentile=args.max_far_percentile,
        fov_extend=args.fov_extend,
        seed=args.seed,
        object_points=object_points,
        T=args.T_views,
        B=args.B_bins,
        beta=args.beta,
    )

    if not selected:
        logger.error("No images were selected.")
        return 1

    # ------------------------------------------------------------------
    # 6. Score & save
    # ------------------------------------------------------------------
    scores = compute_scores(selected, candidates, args.grid_deg, object_points)
    save_selected_json(selected, scores, out_dir / "selected_images.json", M)
    save_summary_csv(selected, scores, out_dir / "summary.csv", M)

    # ------------------------------------------------------------------
    # 7. Visualisation
    # ------------------------------------------------------------------
    logger.info("Building 3D visualisation …")
    plot_all = candidates
    MAX_PLOT_UNSEL = 2000
    if len(plot_all) > MAX_PLOT_UNSEL:
        rng = np.random.default_rng(args.seed)
        sel_set = {c.image_name for c in selected}
        unsel = [c for c in plot_all if c.image_name not in sel_set]
        keep = list(rng.choice(len(unsel), min(MAX_PLOT_UNSEL, len(unsel)), replace=False))
        plot_all = [unsel[i] for i in keep] + selected
        logger.info("Plot: subsampled unselected cameras to %d for performance.", len(keep))

    try:
        fig = build_sphere_plot(
            all_cameras=plot_all,
            selected=selected,
            O=O,
            grid_deg=args.grid_deg,
            pointcloud=pointcloud,
            show_arrows=not args.no_arrows,
            object_points=object_points,
        )
        save_figure_with_gallery(fig, selected, out_dir / "sphere_plot.html")
    except Exception as exc:
        logger.warning("Visualisation failed: %s  (other outputs still saved)", exc,
                       exc_info=args.verbose)

    logger.info("Done. All outputs written to: %s", out_dir.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
