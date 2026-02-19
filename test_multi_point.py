"""
test_multi_point.py
-------------------
Minimal tests for multi-point (M > 1) selection support.

Run with:
    pytest test_multi_point.py -v
or:
    python test_multi_point.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import List

import numpy as np

# Ensure local modules are on the path when running directly
sys.path.insert(0, str(Path(__file__).parent))

from io_utils import CameraInfo
from selection import select_images


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_rotation_toward(C: np.ndarray, target: np.ndarray) -> np.ndarray:
    """
    Build a world-to-camera rotation R such that the camera at C looks toward
    target.  R[2] (forward axis in world) points from C toward target.
    """
    forward = target - C
    norm = np.linalg.norm(forward)
    if norm < 1e-9:
        return np.eye(3)
    forward = forward / norm

    # Choose an up vector not parallel to forward
    up = np.array([0.0, 1.0, 0.0])
    if abs(np.dot(forward, up)) > 0.99:
        up = np.array([0.0, 0.0, 1.0])

    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    up2 = np.cross(right, forward)

    # World-to-camera: rows = [right, up2, forward] in camera space
    return np.array([right, up2, forward], dtype=float)


def _build_rotation_away(C: np.ndarray, target: np.ndarray) -> np.ndarray:
    """
    Build a world-to-camera rotation R such that the camera at C looks AWAY
    from target  (i.e. target is behind the sensor).
    """
    R_toward = _build_rotation_toward(C, target)
    # Flip the forward axis: negate rows 0 and 2, keep row 1
    R_away = R_toward.copy()
    R_away[0] = -R_toward[0]
    R_away[2] = -R_toward[2]
    return R_away


def _make_cam(
    name: str,
    C: np.ndarray,
    R: np.ndarray,
    object_points: List[np.ndarray],
    grid_deg: float = 30.0,
) -> CameraInfo:
    cam = CameraInfo(image_name=name, C=np.array(C, dtype=float), R=R)
    cam.compute_all_points(object_points, grid_deg=grid_deg, check_visibility=True)
    return cam


# ---------------------------------------------------------------------------
# Test 1 – camera looking away fails visibility for both points
# ---------------------------------------------------------------------------

def test_looking_away_fails_visibility():
    """
    A camera that looks away from both object points must have
    point_visible[k] == False for all k.
    """
    P0 = np.array([0.0,  0.0, 0.0])
    P1 = np.array([10.0, 0.0, 0.0])
    object_points = [P0, P1]

    # Camera far along +X axis, looking AWAY from origin (i.e. looking in +X direction)
    C = np.array([100.0, 0.0, 0.0])
    R_away = _build_rotation_away(C, P0)

    cam = _make_cam("cam_away", C, R_away, object_points)

    assert cam.point_visible[0] is False, (
        "P0 should NOT be visible when camera looks away"
    )
    assert cam.point_visible[1] is False, (
        "P1 should NOT be visible when camera looks away"
    )
    print("PASS  test_looking_away_fails_visibility")


# ---------------------------------------------------------------------------
# Test 2 – a camera looking toward both points sees both
# ---------------------------------------------------------------------------

def test_looking_toward_sees_both():
    """
    A camera between the two points, looking toward P0, should see P0.
    A camera from far away looking at the midpoint should see both points.
    """
    P0 = np.array([0.0,  0.0, 0.0])
    P1 = np.array([1.0,  0.0, 0.0])
    object_points = [P0, P1]
    midpoint = (P0 + P1) / 2.0

    # Camera above the midpoint, looking straight down
    C = np.array([0.5, 0.0, 50.0])
    R = _build_rotation_toward(C, midpoint)
    cam = _make_cam("cam_above", C, R, object_points)

    assert cam.point_visible[0] is True, "P0 should be visible from above"
    assert cam.point_visible[1] is True, "P1 should be visible from above"
    print("PASS  test_looking_toward_sees_both")


# ---------------------------------------------------------------------------
# Test 3 – selection increases per-point counts and bins
# ---------------------------------------------------------------------------

def test_selection_increases_coverage():
    """
    After selecting images, each point should accumulate view counts and
    distinct heading/pitch bins.
    """
    P0 = np.array([0.0,  0.0, 0.0])
    P1 = np.array([50.0, 0.0, 0.0])
    object_points = [P0, P1]
    midpoint = (P0 + P1) / 2.0

    cameras: List[CameraInfo] = []
    # Generate cameras on a circle around the midpoint, all looking inward
    for i, angle_deg in enumerate(range(0, 360, 20)):
        angle = math.radians(angle_deg)
        r = 80.0
        C = np.array([
            midpoint[0] + r * math.cos(angle),
            midpoint[1] + r * math.sin(angle),
            midpoint[2] + 30.0,     # slight elevation
        ])
        R = _build_rotation_toward(C, midpoint)
        cam = _make_cam(f"cam_{i:02d}", C, R, object_points)
        cameras.append(cam)

    # At least some cameras should see each point
    sees_P0 = sum(1 for c in cameras if c.point_visible[0])
    sees_P1 = sum(1 for c in cameras if c.point_visible[1])
    assert sees_P0 > 0, "No camera sees P0 — check test geometry"
    assert sees_P1 > 0, "No camera sees P1 — check test geometry"

    selected = select_images(
        cameras=cameras,
        X=8,
        grid_deg=30.0,
        object_points=object_points,
        T=3,
        B=4,
        beta=1.0,
        lambda_dist=1.0,
        alpha_redundancy=1.0,
        alpha_offaxis=0.0,       # off-axis penalty off (no K intrinsics in test)
        max_off_axis_deg=180.0,  # fallback: allow all angles (no K)
    )

    assert len(selected) > 0, "No images were selected"

    # Tally per-point coverage from selected cameras
    count = [0, 0]
    bins: list = [set(), set()]
    for cam in selected:
        for k in range(2):
            if cam.point_visible[k]:
                count[k] += 1
                bins[k].add((cam.point_theta_bin[k], cam.point_phi_bin[k]))

    assert count[0] > 0, "Point 0 has zero views after selection"
    assert count[1] > 0, "Point 1 has zero views after selection"
    assert len(bins[0]) > 0, "Point 0 has no distinct bins after selection"
    assert len(bins[1]) > 0, "Point 1 has no distinct bins after selection"
    print(
        f"PASS  test_selection_increases_coverage  "
        f"(selected={len(selected)}, counts={count}, n_bins={[len(b) for b in bins]})"
    )


# ---------------------------------------------------------------------------
# Test 4 – single-point path is unchanged (backward compat)
# ---------------------------------------------------------------------------

def test_single_point_backward_compat():
    """
    With a single object point the per-point lists have exactly one element
    and the single-point fields match.
    """
    P0 = np.array([5.0, 3.0, 1.0])
    C  = np.array([5.0, 3.0, 50.0])
    R  = _build_rotation_toward(C, P0)

    cam = CameraInfo(image_name="cam_single", C=C, R=R)
    cam.compute_all_points([P0], grid_deg=30.0, check_visibility=True)

    assert len(cam.point_visible)    == 1
    assert len(cam.point_r)          == 1
    assert len(cam.point_theta_bin)  == 1
    assert len(cam.point_phi_bin)    == 1

    # Single-point fields must match per-point lists
    assert cam.visible   == cam.point_visible[0]
    assert cam.in_frame  == cam.point_in_frame[0]
    assert abs(cam.r     - cam.point_r[0])         < 1e-9
    assert abs(cam.theta - cam.point_theta[0])     < 1e-9
    assert abs(cam.phi   - cam.point_phi[0])       < 1e-9
    assert cam.theta_bin == cam.point_theta_bin[0]
    assert cam.phi_bin   == cam.point_phi_bin[0]
    print("PASS  test_single_point_backward_compat")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    test_looking_away_fails_visibility()
    test_looking_toward_sees_both()
    test_selection_increases_coverage()
    test_single_point_backward_compat()
    print("\nAll tests passed.")
