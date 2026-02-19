"""
selection.py
------------
Greedy spherical-coverage image selection with distance scoring,
redundancy penalty, connectivity check, and multi-point support.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from io_utils import CameraInfo

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _angle_between(u1: np.ndarray, u2: np.ndarray) -> float:
    """Return angle in degrees between two unit vectors."""
    cos = float(np.clip(np.dot(u1, u2), -1.0, 1.0))
    return math.degrees(math.acos(cos))


def _cosine_similarity(u1: np.ndarray, u2: np.ndarray) -> float:
    return float(np.clip(np.dot(u1, u2), -1.0, 1.0))


def _get_neighbors(
    theta_bin: int,
    phi_bin: int,
    n_theta: int,
    n_phi: int,
) -> Set[Tuple[int, int]]:
    """Return the 8-connected neighbourhood cells (wrapping in theta)."""
    cells: Set[Tuple[int, int]] = set()
    for dt in (-1, 0, 1):
        for dp in (-1, 0, 1):
            tb = (theta_bin + dt) % n_theta
            pb = phi_bin + dp
            if 0 <= pb < n_phi:
                cells.add((tb, pb))
    return cells


def _footprint(
    cam: CameraInfo,
    n_theta: int,
    n_phi: int,
    fov_extend: bool = False,
) -> Set[Tuple[int, int]]:
    """Single-point footprint from cam.theta_bin / phi_bin (backward compat)."""
    cells: Set[Tuple[int, int]] = {(cam.theta_bin, cam.phi_bin)}
    if fov_extend:
        cells |= _get_neighbors(cam.theta_bin, cam.phi_bin, n_theta, n_phi)
    return cells


def _point_footprint(
    cam: CameraInfo,
    k: int,
    n_theta: int,
    n_phi: int,
    fov_extend: bool = False,
) -> Set[Tuple[int, int]]:
    """Footprint for camera/point pair (k-th object point)."""
    t = cam.point_theta_bin[k]
    p = cam.point_phi_bin[k]
    cells: Set[Tuple[int, int]] = {(t, p)}
    if fov_extend:
        cells |= _get_neighbors(t, p, n_theta, n_phi)
    return cells


def _ensure_point_data(cameras: List[CameraInfo], M: int) -> None:
    """
    If cameras have no per-point data (old callers), synthesise it from the
    single-point fields so the rest of the code works uniformly.
    """
    for cam in cameras:
        if not cam.point_visible:
            cam.point_visible = [cam.visible] * M
            cam.point_in_frame = [cam.in_frame] * M
            cam.point_off_axis_deg = [cam.off_axis_deg] * M
            cam.point_theta_bin = [cam.theta_bin] * M
            cam.point_phi_bin = [cam.phi_bin] * M
            cam.point_r = [cam.r] * M


def _sees_point(cam: CameraInfo, k: int, max_off_axis_deg: float) -> bool:
    """True when camera can validly observe point k."""
    if not cam.point_visible[k]:
        return False
    if cam.K is not None and cam.width > 0 and cam.height > 0:
        return cam.point_in_frame[k]
    return cam.point_off_axis_deg[k] <= max_off_axis_deg


# ---------------------------------------------------------------------------
# Main selection function
# ---------------------------------------------------------------------------

def select_images(
    cameras: List[CameraInfo],
    X: int,
    grid_deg: float = 15.0,
    lambda_dist: float = 0.3,
    alpha_redundancy: float = 1.0,
    alpha_offaxis: float = 0.5,
    redundancy_angle_deg: float = 10.0,
    max_off_axis_deg: float = 70.0,
    max_far_percentile: float = 0.9,
    fov_extend: bool = False,
    connectivity_angle_deg: float = 20.0,
    bridge_budget_frac: float = 0.10,
    seed: int = 42,
    # --- Multi-point parameters ---
    object_points: Optional[List[np.ndarray]] = None,
    T: int = 3,     # min views required per object point
    B: int = 4,     # min distinct bins required per object point
    beta: float = 1.0,  # weight for bin-diversity gain
) -> List[CameraInfo]:
    """
    Greedy spherical-coverage selection with rotation-based visibility filtering.

    Supports M object points (1–4).  When ``object_points`` is supplied with
    M > 1, the utility function is:

        utility(i) = gain_views + beta * gain_bins
                     + lambda_dist * dist_score(i)
                     - alpha_redundancy * redundancy(i)
                     - alpha_offaxis * offaxis_penalty(i)

    where:
        gain_views  = Σ_k  [sees(i,k)  and  count[k] < T]
        gain_bins   = Σ_k  [sees(i,k)  and  bin_ik ∉ CoveredBins[k]
                             and  |CoveredBins[k]| < B]

    Parameters
    ----------
    cameras : list of CameraInfo
        Must have per-point data (compute_all_points) already computed.
    X : target number of selected images
    grid_deg : grid cell size in degrees
    lambda_dist : weight for distance score
    alpha_redundancy : weight for redundancy penalty
    alpha_offaxis : weight for off-axis penalty
    redundancy_angle_deg : angle threshold for redundancy
    max_off_axis_deg : hard cutoff for off-axis angle (fallback when no K)
    max_far_percentile : distance score capped at this percentile
    fov_extend : let each camera cover its 8-connected grid neighbours
    connectivity_angle_deg : max gap for "connected" check
    bridge_budget_frac : fraction of X allowed as extra bridge cameras
    seed : random seed for tie-breaking
    object_points : list of world-space object points (M points)
    T : minimum views per point (coverage bridge activates below this)
    B : maximum bins tracked per point (bin gain capped when reached)
    beta : weight for bin-diversity gain relative to view gain
    """
    rng = np.random.default_rng(seed)

    if not cameras:
        logger.warning("No cameras to select from.")
        return []

    # ------------------------------------------------------------------
    # Determine M (number of object points)
    # ------------------------------------------------------------------
    M = len(object_points) if object_points else 1
    _ensure_point_data(cameras, M)

    # ------------------------------------------------------------------
    # Visibility pre-filter:
    # camera must be able to see at least 1 object point
    # ------------------------------------------------------------------
    def _is_valid(cam: CameraInfo) -> bool:
        return any(_sees_point(cam, k, max_off_axis_deg) for k in range(M))

    valid = [c for c in cameras if _is_valid(c)]
    n_invisible  = sum(1 for c in cameras if not any(c.point_visible))
    n_out_frame  = sum(1 for c in cameras if any(c.point_visible) and not _is_valid(c))
    n_filtered   = len(cameras) - len(valid)

    if n_filtered:
        logger.info(
            "Visibility filter: %d cameras removed  "
            "(%d see no point at all,  %d O outside pixel bounds / off-axis > %.0f°).  "
            "%d remain.",
            n_filtered, n_invisible, n_out_frame, max_off_axis_deg, len(valid),
        )
    if not valid:
        logger.error(
            "No cameras pass the visibility filter.  "
            "Check --O / --object_points_file or use --no_visibility_check."
        )
        return []

    cameras = valid
    X = min(X, len(cameras))

    dtheta = math.radians(grid_deg)
    dphi = math.radians(grid_deg)
    n_theta = max(1, int(math.ceil(2 * math.pi / dtheta)))
    n_phi = max(1, int(math.ceil(math.pi / dphi)))

    # Recompute single-point bins (in case grid_deg changed)
    for cam in cameras:
        cam.theta_bin = int(cam.theta / dtheta) % n_theta
        cam.phi_bin = int((cam.phi + math.pi / 2) / dphi)
        cam.phi_bin = max(0, min(cam.phi_bin, n_phi - 1))

    # ------------------------------------------------------------------
    # Distance scores (closer = higher)
    # For M > 1 use mean distance to all object points; M = 1 uses cam.r.
    # ------------------------------------------------------------------
    if M > 1:
        rep_radii = np.array([
            float(np.mean(cam.point_r)) if cam.point_r else cam.r
            for cam in cameras
        ])
    else:
        rep_radii = np.array([c.r for c in cameras])

    far_thresh = np.percentile(rep_radii, max_far_percentile * 100)
    capped_radii = np.minimum(rep_radii, far_thresh)
    eps = 1e-6
    inv_dist = 1.0 / (capped_radii + eps)
    dist_score = (inv_dist - inv_dist.min()) / (inv_dist.max() - inv_dist.min() + eps)

    # ------------------------------------------------------------------
    # Per-point coverage state
    # ------------------------------------------------------------------
    covered_bins: List[Set[Tuple[int, int]]] = [set() for _ in range(M)]
    count: List[int] = [0] * M

    # Pre-build per-camera per-point footprints
    cam_point_fp: List[List[Set[Tuple[int, int]]]] = [
        [_point_footprint(cam, k, n_theta, n_phi, fov_extend) for k in range(M)]
        for cam in cameras
    ]

    selected_idx: List[int] = []
    remaining: Set[int] = set(range(len(cameras)))

    logger.info(
        "Starting greedy selection: %d cameras → %d images, grid %g°, M=%d point(s)",
        len(cameras), X, grid_deg, M,
    )

    # ------------------------------------------------------------------
    # Greedy loop
    # ------------------------------------------------------------------
    for step in range(X):
        best_idx: Optional[int] = None
        best_utility = -1e18

        for i in remaining:
            cam = cameras[i]

            # --- per-point gains ---
            gain_views = 0
            gain_bins = 0
            for k in range(M):
                if not _sees_point(cam, k, max_off_axis_deg):
                    continue
                if count[k] < T:
                    gain_views += 1
                if len(covered_bins[k]) < B:
                    fp = cam_point_fp[i][k]
                    if fp - covered_bins[k]:     # any new bin?
                        gain_bins += 1

            # --- redundancy penalty (relative to primary u for M=1 compat) ---
            redundancy = 0.0
            if selected_idx:
                sims = [
                    _cosine_similarity(cam.u, cameras[j].u)
                    for j in selected_idx
                ]
                max_sim = max(sims)
                threshold_cos = math.cos(math.radians(redundancy_angle_deg))
                if max_sim > threshold_cos:
                    redundancy = (max_sim - threshold_cos) / (1.0 - threshold_cos + eps)

            # --- off-axis penalty: use primary point (backward compat) ---
            offaxis_penalty = cam.off_axis_deg / max(max_off_axis_deg, eps)

            utility = (
                gain_views
                + beta * gain_bins
                + lambda_dist * float(dist_score[i])
                - alpha_redundancy * redundancy
                - alpha_offaxis * offaxis_penalty
                + rng.uniform(0, 1e-8)   # tiny noise for deterministic tie-break
            )

            if utility > best_utility:
                best_utility = utility
                best_idx = i

        if best_idx is None:
            break

        selected_idx.append(best_idx)
        remaining.discard(best_idx)

        # Update per-point coverage
        cam = cameras[best_idx]
        for k in range(M):
            if _sees_point(cam, k, max_off_axis_deg):
                count[k] += 1
                covered_bins[k] |= cam_point_fp[best_idx][k]

        logger.debug(
            "Step %d: selected '%s'  utility=%.4f  counts=%s  bins=%s",
            step + 1, cam.image_name, best_utility,
            count, [len(cb) for cb in covered_bins],
        )

    logger.info(
        "Greedy selected %d images. Per-point counts: %s, bins: %s",
        len(selected_idx), count, [len(cb) for cb in covered_bins],
    )

    # ------------------------------------------------------------------
    # Coverage bridge: ensure count[k] >= T for every point k
    # ------------------------------------------------------------------
    bridge_budget = max(1, int(math.ceil(bridge_budget_frac * X)))
    bridges_cov = 0

    while bridges_cov < bridge_budget:
        needy = [k for k in range(M) if count[k] < T]
        if not needy:
            break

        best_bridge: Optional[int] = None
        best_score = -1e18

        for i in remaining:
            cam = cameras[i]
            score = sum(
                1.0 + lambda_dist * float(dist_score[i])
                for k in needy
                if _sees_point(cam, k, max_off_axis_deg)
            )
            if score > best_score:
                best_score = score
                best_bridge = i

        if best_bridge is None or best_score <= 0:
            break

        selected_idx.append(best_bridge)
        remaining.discard(best_bridge)
        cam = cameras[best_bridge]
        for k in range(M):
            if _sees_point(cam, k, max_off_axis_deg):
                count[k] += 1
                covered_bins[k] |= cam_point_fp[best_bridge][k]
        bridges_cov += 1
        logger.info(
            "Coverage bridge camera '%s' added (needy points %s, counts now %s).",
            cam.image_name, needy, count,
        )

    # ------------------------------------------------------------------
    # Connectivity check (existing logic, operates on u vectors)
    # ------------------------------------------------------------------
    threshold_cos = math.cos(math.radians(connectivity_angle_deg))

    bridges_conn = 0
    while bridges_conn < bridge_budget:
        isolated = [
            i for i in selected_idx
            if not any(
                _cosine_similarity(cameras[i].u, cameras[j].u) >= threshold_cos
                for j in selected_idx if j != i
            )
        ]
        if not isolated:
            break

        best_conn: Optional[int] = None
        best_conn_score = -1e18
        pivot_u = cameras[isolated[0]].u

        for k in remaining:
            sim_to_pivot = _cosine_similarity(cameras[k].u, pivot_u)
            score = sim_to_pivot + lambda_dist * float(dist_score[k])
            if score > best_conn_score:
                best_conn_score = score
                best_conn = k

        if best_conn is None:
            break

        selected_idx.append(best_conn)
        remaining.discard(best_conn)
        cam = cameras[best_conn]
        for k in range(M):
            if _sees_point(cam, k, max_off_axis_deg):
                count[k] += 1
                covered_bins[k] |= cam_point_fp[best_conn][k]
        bridges_conn += 1
        logger.info(
            "Added connectivity bridge '%s'.", cam.image_name,
        )

    if bridges_cov or bridges_conn:
        logger.info(
            "Bridge summary: %d coverage bridges, %d connectivity bridges.",
            bridges_cov, bridges_conn,
        )

    return [cameras[i] for i in selected_idx]


# ---------------------------------------------------------------------------
# Scoring summary
# ---------------------------------------------------------------------------

def compute_scores(
    selected: List[CameraInfo],
    all_cameras: List[CameraInfo],
    grid_deg: float = 15.0,
    object_points: Optional[List[np.ndarray]] = None,
) -> Dict[str, Any]:
    """Compute coverage statistics for the selected set.

    Returns a dict with overall stats and, when *object_points* is provided,
    per-point coverage counts and unique bin counts.
    """
    dtheta = math.radians(grid_deg)
    dphi = math.radians(grid_deg)
    n_theta = max(1, int(math.ceil(2 * math.pi / dtheta)))
    n_phi = max(1, int(math.ceil(math.pi / dphi)))
    total_cells = n_theta * n_phi

    # Single-point (primary) coverage — backward compat
    covered: Set[Tuple[int, int]] = set()
    for cam in selected:
        covered.add((cam.theta_bin, cam.phi_bin))

    # Angular gaps (using primary u vectors)
    us = np.array([c.u for c in selected]) if selected else np.zeros((0, 3))
    if len(us) > 1:
        sims = us @ us.T
        np.fill_diagonal(sims, -2.0)
        max_sims = sims.max(axis=1)
        angles = np.degrees(np.arccos(np.clip(max_sims, -1, 1)))
        max_gap = float(angles.max())
        mean_gap = float(angles.mean())
    else:
        max_gap = mean_gap = 180.0

    radii = [c.r for c in selected]
    scores: Dict[str, Any] = {
        "n_selected": len(selected),
        "grid_cells_covered": len(covered),
        "total_grid_cells": total_cells,
        "coverage_fraction": len(covered) / total_cells,
        "max_angular_gap_deg": max_gap,
        "mean_nearest_angle_deg": mean_gap,
        "mean_distance": float(np.mean(radii)) if radii else 0.0,
        "min_distance": float(np.min(radii)) if radii else 0.0,
        "max_distance": float(np.max(radii)) if radii else 0.0,
    }

    # Per-point stats
    M = len(object_points) if object_points else 0
    if M > 0 and selected and selected[0].point_visible:
        per_point: Dict[str, Dict[str, Any]] = {}
        for k in range(M):
            pt_count = sum(
                1 for cam in selected if k < len(cam.point_visible) and cam.point_visible[k]
            )
            pt_bins: Set[Tuple[int, int]] = set()
            for cam in selected:
                if k < len(cam.point_theta_bin) and k < len(cam.point_visible) and cam.point_visible[k]:
                    pt_bins.add((cam.point_theta_bin[k], cam.point_phi_bin[k]))
            per_point[str(k)] = {
                "count": pt_count,
                "n_bins": len(pt_bins),
            }
        scores["per_point_coverage"] = per_point

    return scores
