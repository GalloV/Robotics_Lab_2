"""
Lab 2 - Part 1: 3D position of a pixel in the camera frame.

Pinhole camera model:
    Z = depth(u, v)
    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy

Run from the folder that contains rgb.png and depth.png:
    python3 part1_pixel_3d.py
"""

import cv2
import numpy as np

# --- Camera intrinsic parameters (given in the lab) ---
fx, fy = 423.4491, 422.2826
cx, cy = 409.6316, 245.0037

# --- Depth scale ---
# A RealSense-style depth PNG stores depth in millimetres, so we divide by 1000
# to get metres. If your numbers look off by a factor, try DEPTH_SCALE = 5000.0
# (the TUM RGB-D convention).
DEPTH_SCALE = 1000.0

# --- Load images ---
rgb = cv2.imread('rgb.png')                                   # optional, only for display
depth = cv2.imread('depth.png', cv2.IMREAD_UNCHANGED)
if depth is None:
    raise FileNotFoundError("Could not read depth.png - run the script from the folder that contains it.")
depth = depth.astype(np.float32) / DEPTH_SCALE                # now in metres

# --- Pixel of interest (u = column, v = row) ---
u, v = 424, 240

# depth is indexed [row, column] = [v, u]
Z = float(depth[v, u])

if Z <= 0 or np.isnan(Z):
    raise ValueError(f"Invalid depth at pixel ({u},{v}): {Z}")

X = (u - cx) * Z / fx
Y = (v - cy) * Z / fy

print(f"Pixel (u={u}, v={v})")
print(f"Z = {Z:.4f} m")
print(f"X = {X:.4f} m")
print(f"Y = {Y:.4f} m")
print(f"3D position in the camera frame: ({X:.4f}, {Y:.4f}, {Z:.4f}) metres")
