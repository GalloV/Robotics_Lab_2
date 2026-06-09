"""
Lab 2 - Part 3: minimal RGB-D visual odometry, compared with ground truth.

For each consecutive pair of frames (k-1) -> k:
    1. Load grayscale RGB + depth.
    2. Detect ORB features and match them.
    3. Back-project matched keypoints of frame (k-1) into 3D using depth.
    4. Use the matched 2D keypoints of frame k.
    5. Estimate the relative pose with solvePnPRansac.
    6. Accumulate poses to build the global trajectory.

Outputs:
    trajectory_estimated.png
    trajectory_groundtruth.png
    trajectory_comparison.png
    + prints the translation RMSE.

Expected dataset layout (run the script next to the "Line" folder, or change DATASET):
    Line/
        rgb/000000.png ...
        depth/000000.png ...
        associated.txt        # timestamp_rgb rgb/xxx.png timestamp_depth depth/xxx.png
        groundtruth.txt       # timestamp tx ty tz qx qy qz qw
"""

import os
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")          # save figures without a display
import matplotlib.pyplot as plt

# ------------------------- Configuration -------------------------
DATASET = "rgbd_dataset_freiburg1_xyz"
ASSOC = os.path.join(DATASET, "associated.txt")
GT    = os.path.join(DATASET, "groundtruth.txt")

fx, fy = 525.0, 525.0
cx, cy = 319.5, 239.5
K = np.array([[fx, 0,  cx],
              [0,  fy, cy],
              [0,  0,  1]], dtype=np.float64)

DEPTH_SCALE = 5000.0         # mm -> m. Try 5000.0 if the scale looks wrong.
MIN_DEPTH = 0.1                # ignore depth closer than this (m)
MAX_DEPTH = 10.0               # ignore depth farther than this (m)


# ------------------------- Helpers -------------------------
def load_associations(path):
    pairs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.split()
            # timestamp_rgb  rgb/xxx.png  timestamp_depth  depth/xxx.png
            pairs.append((float(p[0]), p[1], float(p[2]), p[3]))
    return pairs


def load_groundtruth(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            v = list(map(float, line.split()))
            rows.append(v[:8])     # timestamp tx ty tz qx qy qz qw
    return np.array(rows)


def nearest_gt_row(gt, ts):
    """Return the ground-truth row whose timestamp is closest to ts."""
    idx = np.argmin(np.abs(gt[:, 0] - ts))
    return gt[idx]


def quat_to_R(qx, qy, qz, qw):
    n = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw),     2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw),     1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw),     2 * (qy * qz + qx * qw),     1 - 2 * (qx * qx + qy * qy)],
    ])


def backproject(pts2d, depth):
    """Back-project 2D pixels to 3D camera-frame points. Returns (Nx3, valid mask)."""
    pts3d, valid = [], []
    h, w = depth.shape
    for (u, v) in pts2d:
        ui, vi = int(round(u)), int(round(v))
        if not (0 <= vi < h and 0 <= ui < w):
            pts3d.append([0, 0, 0]); valid.append(False); continue
        Z = depth[vi, ui]
        if np.isnan(Z) or Z <= MIN_DEPTH or Z > MAX_DEPTH:
            pts3d.append([0, 0, 0]); valid.append(False); continue
        X = (ui - cx) * Z / fx
        Y = (vi - cy) * Z / fy
        pts3d.append([X, Y, Z]); valid.append(True)
    return np.array(pts3d, dtype=np.float64), np.array(valid, dtype=bool)


# ------------------------- Visual odometry -------------------------
orb = cv2.ORB_create(nfeatures=2000)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

pairs = load_associations(ASSOC)
gt = load_groundtruth(GT)

# Start the estimated trajectory at the first ground-truth pose so the two
# trajectories live in the same coordinate frame (otherwise the RMSE is meaningless).
first = nearest_gt_row(gt, pairs[0][0])
T = np.eye(4)
T[:3, :3] = quat_to_R(*first[4:8])
T[:3, 3] = first[1:4]

traj_est, traj_gt = [], []
prev_gray, prev_depth = None, None

for i, (ts_rgb, rgb_path, ts_depth, depth_path) in enumerate(pairs):
    gray = cv2.imread(os.path.join(DATASET, rgb_path), cv2.IMREAD_GRAYSCALE)
    depth = cv2.imread(os.path.join(DATASET, depth_path), cv2.IMREAD_UNCHANGED)
    if gray is None or depth is None:
        print(f"Skipping frame {i}: could not read images.")
        continue
    depth = depth.astype(np.float32) / DEPTH_SCALE

    if prev_gray is not None:
        kp1, des1 = orb.detectAndCompute(prev_gray, None)
        kp2, des2 = orb.detectAndCompute(gray, None)

        if des1 is not None and des2 is not None and len(kp1) > 8 and len(kp2) > 8:
            matches = bf.match(des1, des2)
            matches = sorted(matches, key=lambda m: m.distance)

            pts_prev = np.float32([kp1[m.queryIdx].pt for m in matches])
            pts_cur = np.float32([kp2[m.trainIdx].pt for m in matches])

            obj3d, valid = backproject(pts_prev, prev_depth)
            obj3d = obj3d[valid]
            img2d = pts_cur[valid]

            if len(obj3d) >= 6:
                ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                    obj3d, img2d, K, None,
                    reprojectionError=3.0, iterationsCount=200)
                if ok:
                    R, _ = cv2.Rodrigues(rvec)
                    T_rel = np.eye(4)
                    T_rel[:3, :3] = R
                    T_rel[:3, 3] = tvec.flatten()
                    # T_rel maps points from frame (k-1) to frame k.
                    # The camera-to-world pose accumulates with its inverse.
                    T = T @ np.linalg.inv(T_rel)

    traj_est.append(T[:3, 3].copy())
    traj_gt.append(nearest_gt_row(gt, ts_rgb)[1:4])
    prev_gray, prev_depth = gray, depth

traj_est = np.array(traj_est)
traj_gt = np.array(traj_gt)

# ------------------------- RMSE -------------------------
diff = traj_est - traj_gt
rmse = np.sqrt(np.mean(np.sum(diff ** 2, axis=1)))
print(f"\nFrames used: {len(traj_est)}")
print(f"Translation RMSE: {rmse:.4f} m")

# ------------------------- Plots (top view: x vs z) -------------------------
plt.figure(figsize=(8, 6))
plt.plot(traj_est[:, 0], traj_est[:, 2], 'b-', label='Estimated')
plt.plot(traj_gt[:, 0],  traj_gt[:, 2],  'r--', label='Ground truth')
plt.xlabel('x [m]'); plt.ylabel('z [m]')
plt.title(f'RGB-D Visual Odometry vs Ground Truth  (RMSE = {rmse:.3f} m)')
plt.axis('equal'); plt.grid(True); plt.legend()
plt.savefig('trajectory_comparison.png', dpi=150, bbox_inches='tight')

plt.figure(figsize=(7, 6))
plt.plot(traj_est[:, 0], traj_est[:, 2], 'b-')
plt.xlabel('x [m]'); plt.ylabel('z [m]'); plt.title('Estimated trajectory (top view)')
plt.axis('equal'); plt.grid(True)
plt.savefig('trajectory_estimated.png', dpi=150, bbox_inches='tight')

plt.figure(figsize=(7, 6))
plt.plot(traj_gt[:, 0], traj_gt[:, 2], 'r--')
plt.xlabel('x [m]'); plt.ylabel('z [m]'); plt.title('Ground truth trajectory (top view)')
plt.axis('equal'); plt.grid(True)
plt.savefig('trajectory_groundtruth.png', dpi=150, bbox_inches='tight')

print("Saved trajectory_estimated.png, trajectory_groundtruth.png, trajectory_comparison.png")
