"""
Lab 2 - Part 2: ORB feature extraction and matching between two images.

Pipeline:
    1. Load both images in grayscale.
    2. Detect ORB keypoints and compute descriptors.
    3. Match descriptors with a brute-force matcher (Hamming distance).
    4. Sort matches by quality (smallest distance first).
    5. Draw and save the 50 best matches.

Run from the folder that contains 210rgb.png and 212rgb.png:
    python3 part2_orb_matching.py
"""

import cv2

# --- 1. Load images in grayscale ---
img1 = cv2.imread('210rgb.png', cv2.IMREAD_GRAYSCALE)
img2 = cv2.imread('212rgb.png', cv2.IMREAD_GRAYSCALE)
if img1 is None or img2 is None:
    raise FileNotFoundError("Could not read 210rgb.png / 212rgb.png - check the file names and path.")

# --- 2. Detect ORB keypoints and compute descriptors ---
orb = cv2.ORB_create(nfeatures=1000)
kp1, des1 = orb.detectAndCompute(img1, None)
kp2, des2 = orb.detectAndCompute(img2, None)

# --- 3. Match descriptors (Hamming distance, cross-check for reliability) ---
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
matches = bf.match(des1, des2)

# --- 4. Sort matches: best (smallest distance) first ---
matches = sorted(matches, key=lambda m: m.distance)

print(f"Keypoints in img1: {len(kp1)}")
print(f"Keypoints in img2: {len(kp2)}")
print(f"Total matches:     {len(matches)}")

# --- 5. Draw the 50 best matches ---
img_matches = cv2.drawMatches(
    img1, kp1, img2, kp2,
    matches[:50], None,
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

cv2.imwrite('orb_matches.png', img_matches)
print("Saved orb_matches.png")

# To view it in a window instead (only works on a machine with a display):
# cv2.imshow("ORB Matches", img_matches)
# cv2.waitKey(0)
# cv2.destroyAllWindows()
