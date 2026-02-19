"""
io_utils.py
-----------
Load camera poses and image metadata.

Supported formats
-----------------
* ContextCapture / Bentley BlocksExchange XML  (.xml)  ← auto-detected
* JSON  (array or dict of camera objects)       (.json) ← auto-detected
* COLMAP text export  (directory with cameras.txt + images.txt)

Also provides LAZ/LAS pointcloud loading via laspy, and object-point
loading (JSON/CSV, 1–4 world points).
"""

from __future__ import annotations

import csv as _csv_mod
import json
import logging
import math
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class CameraInfo:
    """Holds pose and metadata for a single camera / image."""
    image_name: str                  # filename (basename)
    C: np.ndarray                    # camera centre in world coords, shape (3,)
    R: np.ndarray                    # rotation matrix 3×3  (world-to-cam)
    K: Optional[np.ndarray] = None   # intrinsics 3×3, may be None
    image_path: Optional[Path] = None

    # Derived spherical coords (filled by compute_spherical)
    r: float = 0.0
    u: np.ndarray = field(default_factory=lambda: np.zeros(3))  # unit dir C→O (outward)
    theta: float = 0.0      # azimuth  [0, 2π)
    phi: float = 0.0        # elevation [-π/2, π/2]
    theta_bin: int = 0
    phi_bin: int = 0

    # Image dimensions — used for exact in-frame projection check
    width: int = 0    # pixels
    height: int = 0   # pixels

    # Rotation-based validity (filled by compute_visibility / compute_all_points)
    # Single-point fields — backward compat, set from points[0] by compute_all_points
    visible: bool = True        # O projects to positive Z in camera space
    in_frame: bool = True       # O projects within [0,W)×[0,H) pixel bounds (needs K)
    off_axis_deg: float = 0.0   # angle between C→O ray and camera optical axis (degrees)

    # Per-point data (filled by compute_all_points; one entry per object point)
    point_r: List[float] = field(default_factory=list)
    point_theta: List[float] = field(default_factory=list)
    point_phi: List[float] = field(default_factory=list)
    point_theta_bin: List[int] = field(default_factory=list)
    point_phi_bin: List[int] = field(default_factory=list)
    point_visible: List[bool] = field(default_factory=list)
    point_in_frame: List[bool] = field(default_factory=list)
    point_off_axis_deg: List[float] = field(default_factory=list)

    def compute_spherical(self, O: np.ndarray, grid_deg: float) -> None:
        """Fill r, u, theta, phi and bin indices given object centre O."""
        v = self.C - O
        self.r = float(np.linalg.norm(v))
        self.u = v / self.r if self.r > 1e-9 else np.array([1.0, 0.0, 0.0])
        self.theta = math.atan2(float(self.u[2]), float(self.u[0])) % (2 * math.pi)
        self.phi = math.asin(float(np.clip(self.u[1], -1.0, 1.0)))
        dtheta = math.radians(grid_deg)
        dphi = math.radians(grid_deg)
        n_phi = max(1, int(math.ceil(math.pi / dphi)))
        self.theta_bin = int(self.theta / dtheta) % max(1, int(math.ceil(2 * math.pi / dtheta)))
        self.phi_bin = max(0, min(int((self.phi + math.pi / 2) / dphi), n_phi - 1))

    def compute_visibility(self, O: np.ndarray, margin_frac: float = 0.02) -> None:
        """
        Compute whether O is visible in this image using the camera rotation and intrinsics.

        Rotation convention (all loaders in this codebase store world-to-cam):
            p_cam   = R @ (O - C)          # object in camera space
            d_world = R[2, :]              # camera +Z axis in world  (= R^T @ [0,0,1])

        Sets
        ----
        self.visible      True when p_cam[2] > 0  (O is in front of the sensor plane).
        self.in_frame     Primary validity flag.
                          • When K and image dimensions are available (e.g. XML cameras):
                            True iff the pixel projection of O lands inside
                            [margin, W-margin) × [margin, H-margin).
                            This is an exact check — no FOV approximation.
                          • Fallback (no K or no dimensions): True iff off_axis_deg < 45°.
        self.off_axis_deg Angle in degrees between the C→O ray and the optical axis.
                          Used as a soft penalty even for in-frame cameras.
                          0° = perfectly centred, 90° = on the side plane.

        Parameters
        ----------
        margin_frac : float
            Fraction of each image dimension to treat as an exclusion margin around
            the border.  Default 0.02 (2%) keeps the object away from the very edge.
        """
        # ------------------------------------------------------------------
        # Step 1: object depth in camera space
        # ------------------------------------------------------------------
        p_cam = self.R @ (O - self.C)
        self.visible = bool(p_cam[2] > 0)

        if not self.visible:
            self.off_axis_deg = 180.0
            self.in_frame = False
            return

        # ------------------------------------------------------------------
        # Step 2: off-axis angle (always computed; used as soft penalty)
        # ------------------------------------------------------------------
        d_world = self.R[2]          # camera forward in world (R_w2c^T @ [0,0,1])
        dir_to_O = O - self.C
        n = float(np.linalg.norm(dir_to_O))
        if n > 1e-9:
            cos_ang = float(np.clip(np.dot(dir_to_O / n, d_world), -1.0, 1.0))
            self.off_axis_deg = math.degrees(math.acos(cos_ang))
        else:
            self.off_axis_deg = 0.0

        # ------------------------------------------------------------------
        # Step 3: exact pixel-projection check (primary validity gate)
        # ------------------------------------------------------------------
        if self.K is not None and self.width > 0 and self.height > 0:
            # Project O into pixel coordinates
            p_norm = p_cam / p_cam[2]          # normalised camera coords
            p_img  = self.K @ p_norm            # [u, v, 1]
            u, v   = float(p_img[0]), float(p_img[1])
            mx = margin_frac * self.width
            my = margin_frac * self.height
            self.in_frame = bool(
                mx <= u < self.width  - mx and
                my <= v < self.height - my
            )
        else:
            # Fallback: no intrinsics — use a conservative 45° half-FOV estimate
            self.in_frame = self.off_axis_deg < 45.0

    def compute_all_points(
        self,
        points: List[np.ndarray],
        grid_deg: float,
        margin_frac: float = 0.02,
        check_visibility: bool = True,
    ) -> None:
        """
        Compute spherical coordinates and (optionally) visibility for M object points.

        Fills the ``point_*`` lists (one entry per point) and also updates the
        single-point fields (r, u, theta, phi, …, visible, in_frame, off_axis_deg)
        using points[0] for backward compatibility.

        Parameters
        ----------
        points : list of np.ndarray shape (3,)
            World-space object points P_0 … P_{M-1}.
        grid_deg : float
            Sphere grid cell size in degrees.
        margin_frac : float
            Border exclusion margin fraction for in-frame check.
        check_visibility : bool
            When False, all point_visible / point_in_frame are set True (skip
            rotation-based filter, e.g. when --no_visibility_check is active).
        """
        dtheta = math.radians(grid_deg)
        dphi = math.radians(grid_deg)
        n_theta = max(1, int(math.ceil(2 * math.pi / dtheta)))
        n_phi = max(1, int(math.ceil(math.pi / dphi)))

        self.point_r.clear()
        self.point_theta.clear()
        self.point_phi.clear()
        self.point_theta_bin.clear()
        self.point_phi_bin.clear()
        self.point_visible.clear()
        self.point_in_frame.clear()
        self.point_off_axis_deg.clear()

        for P in points:
            # Spherical coords relative to P
            v = self.C - P
            r = float(np.linalg.norm(v))
            u = v / r if r > 1e-9 else np.array([1.0, 0.0, 0.0])
            theta = math.atan2(float(u[2]), float(u[0])) % (2 * math.pi)
            phi = math.asin(float(np.clip(u[1], -1.0, 1.0)))
            t_bin = int(theta / dtheta) % n_theta
            p_bin = max(0, min(int((phi + math.pi / 2) / dphi), n_phi - 1))

            if not check_visibility:
                vis = True
                in_frm = True
                off_ax = 0.0
            else:
                # Object depth in camera space
                p_cam = self.R @ (P - self.C)
                vis = bool(p_cam[2] > 0)

                if not vis:
                    off_ax = 180.0
                    in_frm = False
                else:
                    # Off-axis angle
                    d_world = self.R[2]
                    dir_to_P = P - self.C
                    n_len = float(np.linalg.norm(dir_to_P))
                    if n_len > 1e-9:
                        cos_ang = float(np.clip(
                            np.dot(dir_to_P / n_len, d_world), -1.0, 1.0
                        ))
                        off_ax = math.degrees(math.acos(cos_ang))
                    else:
                        off_ax = 0.0

                    # In-frame check
                    if self.K is not None and self.width > 0 and self.height > 0:
                        p_norm = p_cam / p_cam[2]
                        p_img = self.K @ p_norm
                        u_px, v_px = float(p_img[0]), float(p_img[1])
                        mx = margin_frac * self.width
                        my = margin_frac * self.height
                        in_frm = bool(
                            mx <= u_px < self.width - mx
                            and my <= v_px < self.height - my
                        )
                    else:
                        in_frm = off_ax < 45.0

            self.point_r.append(r)
            self.point_theta.append(theta)
            self.point_phi.append(phi)
            self.point_theta_bin.append(t_bin)
            self.point_phi_bin.append(p_bin)
            self.point_visible.append(vis)
            self.point_in_frame.append(in_frm)
            self.point_off_axis_deg.append(off_ax)

        # Update single-point (backward-compat) fields using points[0]
        if points:
            self.compute_spherical(points[0], grid_deg)
            if check_visibility:
                self.compute_visibility(points[0], margin_frac)
            else:
                self.visible = True
                self.in_frame = True
                self.off_axis_deg = 0.0

    def view_direction_world(self) -> np.ndarray:
        """Camera optical axis in world coords (unit vector, where the camera looks).

        R is world-to-cam, so the +Z cam axis in world space is R^T @ [0,0,1] = R[2, :].
        """
        return self.R[2].copy()


# ---------------------------------------------------------------------------
# ContextCapture / BlocksExchange XML loader
# ---------------------------------------------------------------------------

def _xml_float(elem: Optional[ET.Element], tag: str, default: float = 0.0) -> float:
    if elem is None:
        return default
    child = elem.find(tag)
    return float(child.text) if child is not None and child.text else default


def _xml_text(elem: Optional[ET.Element], tag: str, default: str = "") -> str:
    if elem is None:
        return default
    child = elem.find(tag)
    return child.text.strip() if child is not None and child.text else default


def _parse_rotation_elem(rot_elem: ET.Element) -> Optional[np.ndarray]:
    """Parse a <Rotation> element with M_00…M_22 children → 3×3 ndarray or None."""
    tags = [
        ("M_00", "M_01", "M_02"),
        ("M_10", "M_11", "M_12"),
        ("M_20", "M_21", "M_22"),
    ]
    rows = []
    for row_tags in tags:
        row = []
        for t in row_tags:
            child = rot_elem.find(t)
            if child is None or not child.text:
                return None
            row.append(float(child.text))
        rows.append(row)
    return np.array(rows, dtype=float)


def _build_K(focal_mm: float, sensor_mm: float, width: int, height: int,
             cx_px: float, cy_px: float) -> np.ndarray:
    """Compute 3×3 intrinsics matrix from ContextCapture metadata."""
    pixel_size_mm = sensor_mm / width if width > 0 else 1.0
    fx = focal_mm / pixel_size_mm
    fy = fx  # AspectRatio=1 assumed
    return np.array([[fx, 0.0, cx_px],
                     [0.0, fy, cy_px],
                     [0.0, 0.0, 1.0]], dtype=float)


def load_cameras_xml(
    xml_file: Path,
    images_dir: Optional[Path] = None,
    require_accurate: bool = True,
) -> List[CameraInfo]:
    """
    Parse a Bentley ContextCapture BlocksExchange XML file.

    For each <Photo> that has a valid <Pose> with <Center> and <Rotation>:
      - Camera centre C = (Center.x, Center.y, Center.z)  in project CRS (UTM)
      - Rotation R is the 3×3 world-to-camera matrix (M_00…M_22)
      - K is built from FocalLength, SensorSize, ImageDimensions, PrincipalPoint

    Image matching: the <ImagePath> basename is searched in images_dir.

    Parameters
    ----------
    xml_file : Path
    images_dir : Path, optional
        Directory to search for actual image files.  Only images found here
        are returned (XML entries without a matching file are still returned
        but with image_path=None).
    require_accurate : bool
        If True (default), skip poses where <Accurate>false</Accurate>.
    """
    xml_file = Path(xml_file)
    logger.info("Parsing ContextCapture XML: %s  (%.1f MB)",
                xml_file.name, xml_file.stat().st_size / 1e6)

    # Build a fast lookup: filename → Path
    img_lookup: Dict[str, Path] = {}
    if images_dir is not None:
        images_dir = Path(images_dir)
        for ext in ("*.JPG", "*.jpg", "*.jpeg", "*.JPEG",
                    "*.PNG", "*.png", "*.TIF", "*.tif", "*.TIFF", "*.tiff"):
            for p in images_dir.rglob(ext):
                img_lookup[p.name.upper()] = p
        logger.info("Index: %d images in %s", len(img_lookup), images_dir)

    # Parse XML
    try:
        tree = ET.parse(str(xml_file))
        root = tree.getroot()
    except ET.ParseError as exc:
        raise ValueError(f"Failed to parse XML: {exc}") from exc

    cameras: List[CameraInfo] = []
    skipped_no_pose = 0
    skipped_inaccurate = 0
    skipped_no_file = 0

    # Iterate over all Photogroups
    for pg_elem in root.iter("Photogroup"):
        # --- Intrinsics (shared per photogroup) ---
        focal_mm = _xml_float(pg_elem, "FocalLength", 50.0)
        sensor_mm = _xml_float(pg_elem, "SensorSize", 35.9)
        dim_elem = pg_elem.find("ImageDimensions")
        width = int(_xml_float(dim_elem, "Width", 8192)) if dim_elem is not None else 8192
        height = int(_xml_float(dim_elem, "Height", 5460)) if dim_elem is not None else 5460
        pp_elem = pg_elem.find("PrincipalPoint")
        cx = _xml_float(pp_elem, "x", width / 2.0) if pp_elem is not None else width / 2.0
        cy = _xml_float(pp_elem, "y", height / 2.0) if pp_elem is not None else height / 2.0
        K = _build_K(focal_mm, sensor_mm, width, height, cx, cy)

        # --- Photos ---
        for photo_elem in pg_elem.findall("Photo"):
            raw_path = _xml_text(photo_elem, "ImagePath")
            if not raw_path:
                continue
            name = Path(raw_path).name  # just the filename

            # Resolve to local disk
            img_path: Optional[Path] = img_lookup.get(name.upper())
            if img_path is None and images_dir is not None:
                skipped_no_file += 1  # count but still parse pose

            # Pose
            pose_elem = photo_elem.find("Pose")
            if pose_elem is None:
                skipped_no_pose += 1
                continue

            # Center
            center_elem = pose_elem.find("Center")
            if center_elem is None:
                skipped_no_pose += 1
                continue
            if require_accurate:
                acc = _xml_text(center_elem, "Accurate", "true").lower()
                if acc == "false":
                    skipped_inaccurate += 1
                    continue

            cx_w = _xml_float(center_elem, "x")
            cy_w = _xml_float(center_elem, "y")
            cz_w = _xml_float(center_elem, "z")
            C = np.array([cx_w, cy_w, cz_w], dtype=float)

            # Rotation
            rot_elem = pose_elem.find("Rotation")
            if rot_elem is None:
                skipped_no_pose += 1
                continue
            if require_accurate:
                acc = _xml_text(rot_elem, "Accurate", "true").lower()
                if acc == "false":
                    skipped_inaccurate += 1
                    continue

            R = _parse_rotation_elem(rot_elem)
            if R is None:
                logger.warning("Incomplete rotation matrix for '%s'; skipping.", name)
                skipped_no_pose += 1
                continue

            cameras.append(CameraInfo(
                image_name=name,
                C=C,
                R=R,
                K=K.copy(),
                image_path=img_path,
                width=width,
                height=height,
            ))

    n_with_file = sum(1 for c in cameras if c.image_path is not None)
    logger.info(
        "XML parsed: %d cameras with valid pose  "
        "(%d matched to local files, %d skipped/no-pose, "
        "%d skipped/inaccurate, %d xml-entries without local file).",
        len(cameras), n_with_file,
        skipped_no_pose, skipped_inaccurate, skipped_no_file,
    )
    if n_with_file == 0 and images_dir is not None:
        logger.warning(
            "No camera poses matched to local image files in %s.\n"
            "  Filenames in XML (example): %s\n"
            "  Filenames on disk (example): %s",
            images_dir,
            next((c.image_name for c in cameras), "—"),
            next(iter(img_lookup.values()), Path("—")).name,
        )
    return cameras


# ---------------------------------------------------------------------------
# JSON loader
# ---------------------------------------------------------------------------

def _parse_single_camera_json(entry: dict, img_lookup: Dict[str, Path]) -> CameraInfo:
    name = entry["image_name"]
    C = np.array(entry["C"], dtype=float)
    if C.shape != (3,):
        raise ValueError(f"Camera '{name}': C must be length-3, got {C.shape}")
    R = np.array(entry["R"], dtype=float) if "R" in entry else np.eye(3)
    if R.shape != (3, 3):
        raise ValueError(f"Camera '{name}': R must be 3×3, got {R.shape}")
    K: Optional[np.ndarray] = None
    if "K" in entry:
        K = np.array(entry["K"], dtype=float)
        if K.shape != (3, 3):
            logger.warning("Camera '%s': K not 3×3; ignoring.", name)
            K = None
    img_path = img_lookup.get(name.upper())
    if img_path is None and img_lookup:
        logger.debug("Image '%s' not found in images_dir.", name)
    return CameraInfo(image_name=name, C=C, R=R, K=K, image_path=img_path)


def load_cameras_json(
    camera_file: Path,
    images_dir: Optional[Path] = None,
) -> List[CameraInfo]:
    """Load camera poses from JSON (array, {"cameras":[...]}, or {name:{...}})."""
    with open(camera_file, "r", encoding="utf-8") as fh:
        raw = json.load(fh)

    entries: list
    if isinstance(raw, list):
        entries = raw
    elif isinstance(raw, dict):
        if "cameras" in raw:
            entries = raw["cameras"]
        else:
            entries = []
            for key, val in raw.items():
                val = dict(val)
                val.setdefault("image_name", key)
                entries.append(val)
    else:
        raise ValueError("Unsupported JSON structure: expected list or dict.")

    img_lookup: Dict[str, Path] = {}
    if images_dir is not None:
        images_dir = Path(images_dir)
        for ext in ("*.JPG", "*.jpg", "*.jpeg", "*.JPEG", "*.PNG", "*.png",
                    "*.TIF", "*.tif", "*.TIFF", "*.tiff"):
            for p in images_dir.rglob(ext):
                img_lookup[p.name.upper()] = p

    cameras: List[CameraInfo] = []
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict) or "image_name" not in entry or "C" not in entry:
            continue
        try:
            cameras.append(_parse_single_camera_json(entry, img_lookup))
        except (ValueError, KeyError) as exc:
            logger.warning("Skipping JSON entry %d: %s", idx, exc)

    logger.info("Loaded %d cameras from JSON.", len(cameras))
    return cameras


# ---------------------------------------------------------------------------
# COLMAP text loader
# ---------------------------------------------------------------------------

def _quat_to_rot(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    n = math.sqrt(qw**2 + qx**2 + qy**2 + qz**2)
    if n < 1e-9:
        return np.eye(3)
    qw, qx, qy, qz = qw/n, qx/n, qy/n, qz/n
    return np.array([
        [1 - 2*(qy**2 + qz**2),     2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw)],
        [    2*(qx*qy + qz*qw), 1 - 2*(qx**2 + qz**2),     2*(qy*qz - qx*qw)],
        [    2*(qx*qz - qy*qw),     2*(qy*qz + qx*qw), 1 - 2*(qx**2 + qy**2)],
    ])


def load_cameras_colmap(
    colmap_dir: Path,
    images_dir: Optional[Path] = None,
) -> List[CameraInfo]:
    """Load cameras from COLMAP text export (cameras.txt + images.txt)."""
    cameras_txt = colmap_dir / "cameras.txt"
    images_txt  = colmap_dir / "images.txt"
    if not cameras_txt.exists():
        raise FileNotFoundError(f"COLMAP cameras.txt not found: {cameras_txt}")
    if not images_txt.exists():
        raise FileNotFoundError(f"COLMAP images.txt not found: {images_txt}")

    # Parse cameras.txt
    intrinsics: Dict[int, np.ndarray] = {}
    with open(cameras_txt, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            cam_id = int(parts[0]); model = parts[1]
            w = int(parts[2]); h = int(parts[3])
            p = [float(x) for x in parts[4:]]
            if model == "SIMPLE_PINHOLE":
                fx = fy = p[0]; cx = p[1]; cy = p[2]
            elif model == "PINHOLE":
                fx, fy, cx, cy = p[0], p[1], p[2], p[3]
            else:
                fx = fy = p[0] if p else 1.0; cx = w/2; cy = h/2
            intrinsics[cam_id] = np.array([[fx,0,cx],[0,fy,cy],[0,0,1]])

    # Build image lookup
    img_lookup: Dict[str, Path] = {}
    if images_dir is not None:
        images_dir = Path(images_dir)
        for ext in ("*.JPG","*.jpg","*.jpeg","*.PNG","*.png","*.TIF","*.tif"):
            for p in images_dir.rglob(ext):
                img_lookup[p.name.upper()] = p

    # Parse images.txt
    cameras: List[CameraInfo] = []
    with open(images_txt, "r", encoding="utf-8") as fh:
        lines = [l.strip() for l in fh if l.strip() and not l.startswith("#")]
    i = 0
    while i < len(lines):
        parts = lines[i].split()
        if len(parts) < 10:
            i += 1; continue
        try:
            qw,qx,qy,qz = float(parts[1]),float(parts[2]),float(parts[3]),float(parts[4])
            tx,ty,tz    = float(parts[5]),float(parts[6]),float(parts[7])
            cam_id = int(parts[8]); name = parts[9]
        except (ValueError, IndexError):
            i += 2; continue
        R = _quat_to_rot(qw,qx,qy,qz)
        C = -R.T @ np.array([tx,ty,tz])
        K = intrinsics.get(cam_id)
        cameras.append(CameraInfo(
            image_name=name, C=C, R=R, K=K,
            image_path=img_lookup.get(name.upper()),
        ))
        i += 2
    logger.info("Loaded %d cameras from COLMAP text.", len(cameras))
    return cameras


# ---------------------------------------------------------------------------
# Auto-detect & unified entry point
# ---------------------------------------------------------------------------

def load_cameras(
    camera_file: Path,
    images_dir: Optional[Path] = None,
    fmt: str = "auto",
    require_accurate: bool = True,
) -> List[CameraInfo]:
    """
    Load camera poses, auto-detecting format from file extension / content.

    Parameters
    ----------
    camera_file : Path
        - ``.xml``  → ContextCapture BlocksExchange
        - ``.json`` → JSON camera file
        - directory → COLMAP text export
    images_dir : Path, optional
        Directory to resolve image filenames to local paths.
    fmt : str
        'auto' | 'xml' | 'json' | 'colmap'
    require_accurate : bool
        XML only: skip poses flagged as inaccurate (default True).
    """
    camera_file = Path(camera_file)

    if fmt == "auto":
        if camera_file.is_dir():
            fmt = "colmap"
        else:
            ext = camera_file.suffix.lower()
            if ext == ".xml":
                fmt = "xml"
            elif ext == ".json":
                fmt = "json"
            else:
                # Peek at first byte
                try:
                    with open(camera_file, "rb") as fh:
                        head = fh.read(6).lstrip()
                    if head.startswith(b"<"):
                        fmt = "xml"
                    elif head[:1] in (b"{", b"["):
                        fmt = "json"
                    else:
                        fmt = "colmap"
                except Exception:
                    raise ValueError(
                        f"Cannot auto-detect format for: {camera_file}\n"
                        "Pass --camera_fmt xml | json | colmap explicitly."
                    )

    if fmt == "xml":
        return load_cameras_xml(camera_file, images_dir,
                                require_accurate=require_accurate)
    elif fmt == "json":
        return load_cameras_json(camera_file, images_dir)
    elif fmt == "colmap":
        d = camera_file if camera_file.is_dir() else camera_file.parent
        return load_cameras_colmap(d, images_dir)
    else:
        raise ValueError(
            f"Unknown format '{fmt}'. Supported: 'xml', 'json', 'colmap'."
        )


# ---------------------------------------------------------------------------
# Object-points loader  (1–4 world points from JSON or CSV)
# ---------------------------------------------------------------------------

def load_object_points(path: Union[str, Path]) -> List[np.ndarray]:
    """
    Load 1–4 world-space object points from a JSON or CSV file.

    JSON formats accepted
    ---------------------
    * Array of arrays:  ``[[x,y,z], [x,y,z]]``
    * Array of dicts:   ``[{"x":…,"y":…,"z":…}, …]``
    * Dict with key:    ``{"points": [[x,y,z], …]}``

    CSV format
    ----------
    Header row must contain columns ``x``, ``y``, ``z`` (case-insensitive).
    One point per data row.

    Returns
    -------
    list of np.ndarray shape (3,), length 1–4.

    Raises
    ------
    ValueError if the file cannot be parsed or contains < 1 or > 4 points.
    """
    path = Path(path)
    suffix = path.suffix.lower()

    def _row_to_arr(item) -> np.ndarray:
        if isinstance(item, (list, tuple)):
            arr = np.array(item, dtype=float)
        elif isinstance(item, dict):
            arr = np.array([item["x"], item["y"], item["z"]], dtype=float)
        else:
            raise ValueError(f"Unexpected item type: {type(item)}")
        if arr.shape != (3,):
            raise ValueError(f"Each point must have exactly 3 coordinates, got shape {arr.shape}")
        return arr

    if suffix == ".json":
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, list):
            points = [_row_to_arr(item) for item in data]
        elif isinstance(data, dict) and "points" in data:
            points = [_row_to_arr(item) for item in data["points"]]
        else:
            raise ValueError(
                f"Unrecognised JSON format in {path}.\n"
                "Expected: [[x,y,z], …]  or  {{\"points\": [[x,y,z], …]}}"
            )

    elif suffix == ".csv":
        with open(path, "r", newline="", encoding="utf-8") as fh:
            reader = _csv_mod.DictReader(fh)
            # Normalise header to lower-case
            reader.fieldnames = [f.strip().lower() for f in (reader.fieldnames or [])]
            points = []
            for row in reader:
                points.append(
                    np.array([float(row["x"]), float(row["y"]), float(row["z"])], dtype=float)
                )
    else:
        raise ValueError(
            f"Unknown object-points format '{path.suffix}'. Expected .json or .csv"
        )

    if not (1 <= len(points) <= 4):
        raise ValueError(
            f"Expected 1–4 object points, got {len(points)} in {path}"
        )

    logger.info("Loaded %d object point(s) from %s:", len(points), path.name)
    for k, P in enumerate(points):
        logger.info("  P%d = [%.3f, %.3f, %.3f]", k, *P)
    return points


# ---------------------------------------------------------------------------
# LAZ / LAS pointcloud loader
# ---------------------------------------------------------------------------

def load_laz_subsample(
    laz_dir: Path,
    max_points: int = 50_000,
    seed: int = 42,
) -> Optional[np.ndarray]:
    """
    Random subsample of points from all LAZ/LAS files in laz_dir.
    Returns (N,3) float64 or None on failure / missing dependency.
    """
    try:
        import laspy
    except ImportError:
        warnings.warn(
            "laspy not installed – pointcloud skipped.\n"
            "Install: pip install laspy[lazrs]",
            stacklevel=2,
        )
        return None

    laz_dir = Path(laz_dir)
    files = list(laz_dir.glob("*.laz")) + list(laz_dir.glob("*.las")) + \
            list(laz_dir.glob("*.LAZ")) + list(laz_dir.glob("*.LAS"))
    if not files:
        logger.warning("No LAZ/LAS files in %s.", laz_dir)
        return None

    rng = np.random.default_rng(seed)
    all_pts: List[np.ndarray] = []
    per_file = max(1, max_points // len(files))

    for laz_path in files:
        try:
            with laspy.open(str(laz_path)) as las:
                chunks = []
                for chunk in las.chunk_iterator(min(20_000, las.header.point_count or 20_000)):
                    chunks.append(np.column_stack([
                        np.array(chunk.x, np.float64),
                        np.array(chunk.y, np.float64),
                        np.array(chunk.z, np.float64),
                    ]))
            if chunks:
                pts = np.vstack(chunks)
                if len(pts) > per_file:
                    pts = pts[rng.choice(len(pts), per_file, replace=False)]
                all_pts.append(pts)
                logger.info("  %s: %d pts", laz_path.name, len(pts))
        except Exception as exc:
            logger.warning("Failed to read %s: %s", laz_path, exc)

    if not all_pts:
        return None
    combined = np.vstack(all_pts)
    if len(combined) > max_points:
        combined = combined[rng.choice(len(combined), max_points, replace=False)]
    logger.info("Pointcloud subsample: %d points total.", len(combined))
    return combined
