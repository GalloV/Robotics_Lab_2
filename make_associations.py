"""
Build associated.txt for a TUM RGB-D sequence by matching rgb.txt and depth.txt
on nearest timestamp. Produces the exact format part3_rgbd_vo.py expects:

    timestamp_rgb  rgb/xxx.png  timestamp_depth  depth/xxx.png

Run it INSIDE the unzipped sequence folder (the one containing rgb.txt,
depth.txt, groundtruth.txt, rgb/, depth/):

    python3 make_associations.py
"""
import bisect


def read_file_list(path):
    entries = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            entries.append((float(parts[0]), parts[1]))
    return entries


def associate(rgb, depth, max_diff=0.02):
    depth_sorted = sorted(depth)
    dts = [d[0] for d in depth_sorted]
    pairs = []
    for tr, nr in rgb:
        j = bisect.bisect_left(dts, tr)
        best = None
        for k in (j - 1, j):
            if 0 <= k < len(depth_sorted):
                diff = abs(depth_sorted[k][0] - tr)
                if best is None or diff < best[0]:
                    best = (diff, depth_sorted[k])
        if best and best[0] <= max_diff:
            td, nd = best[1]
            pairs.append((tr, nr, td, nd))
    return pairs


if __name__ == "__main__":
    rgb = read_file_list("rgb.txt")
    depth = read_file_list("depth.txt")
    pairs = associate(rgb, depth)
    with open("associated.txt", "w") as f:
        for tr, nr, td, nd in pairs:
            f.write(f"{tr:.6f} {nr} {td:.6f} {nd}\n")
    print(f"Wrote associated.txt with {len(pairs)} matched pairs.")