import open3d as o3d
import numpy as np

# ─── Parameters ───────────────────────────────────────────────────────────────
PLY_PATH        = "maps/m4.ply"
WINDOW_SIZE     = 1.4         # Landing area size (meters)
GRID_STEP       = 0.4         # Step size between window centers (resolution)
VOXEL_SIZE      = 0.01        # Downsampling voxel size (None to disable)
MIN_POINTS      = 30          # Minimum number of points in the window
DZ_THRESHOLD    = 0.035        # Max allowable flatness
Z_DEVIATION     = 0.10         # Remove points >10cm from median
PERCENTILE_CUT  = (5, 95)     # Drop top/bottom % outliers

# ─── Load and Preprocess Point Cloud ──────────────────────────────────────────
pcd = o3d.io.read_point_cloud(PLY_PATH)
if pcd.is_empty():
    raise RuntimeError("Failed to load point cloud")

# Downsample to reduce point count (optional)
if VOXEL_SIZE:
    pcd = pcd.voxel_down_sample(voxel_size=VOXEL_SIZE)

# ─── Step 1: Flatten map using RANSAC plane fitting ───────────────────────────
plane_model, _ = pcd.segment_plane(distance_threshold=0.02, ransac_n=3, num_iterations=1000)
normal = np.array(plane_model[:3]) / np.linalg.norm(plane_model[:3])
z_axis = np.array([0, 0, 1])
v = np.cross(normal, z_axis)
s = np.linalg.norm(v)
c = np.dot(normal, z_axis)
vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
R = np.eye(3) + vx + vx @ vx * ((1 - c) / (s**2 + 1e-6))
pcd.rotate(R, center=(0, 0, 0))

points = np.asarray(pcd.points)
min_x, min_y = points[:, 0].min(), points[:, 1].min()
max_x, max_y = points[:, 0].max(), points[:, 1].max()

# ─── Step 2: Sliding window evaluation ────────────────────────────────────────
safe_centers = []
geoms = [pcd]

x_range = np.arange(min_x, max_x, GRID_STEP)
y_range = np.arange(min_y, max_y, GRID_STEP)
half = WINDOW_SIZE / 2

for cx in x_range:
    for cy in y_range:
        # Get all points within this window
        in_window = np.where(
            (points[:, 0] >= cx - half) & (points[:, 0] <= cx + half) &
            (points[:, 1] >= cy - half) & (points[:, 1] <= cy + half)
        )[0]

        if len(in_window) < MIN_POINTS:
            continue

        zs = points[in_window][:, 2]

        # Percentile clipping
        z_low, z_high = np.percentile(zs, PERCENTILE_CUT)
        zs = zs[(zs >= z_low) & (zs <= z_high)]
        if len(zs) < MIN_POINTS:
            continue

        # Remove points far from local median
        z_med = np.median(zs)
        zs = zs[np.abs(zs - z_med) < Z_DEVIATION]
        if len(zs) < MIN_POINTS:
            continue

        # Check flatness
        z10, z90 = np.percentile(zs, [10, 90])
        dz = z90 - z10
        if dz > DZ_THRESHOLD:
            continue

        # Mark center as safe
        safe_centers.append((cx, cy, np.median(zs)))

        # Visualize the window as a green square tile
        tile = o3d.geometry.TriangleMesh.create_box(
            width=WINDOW_SIZE,
            height=WINDOW_SIZE,
            depth=0.01
        )
        tile.translate([
            cx - WINDOW_SIZE/2,
            cy - WINDOW_SIZE/2,
            z_med + 0.01
        ])
        tile.paint_uniform_color([0, 1, 0])
        geoms.append(tile)

# ─── Step 3: Output Results ───────────────────────────────────────────────────
print(f"\n✅ Detected {len(safe_centers)} safe landing zones.\n")
for i, (x, y, z) in enumerate(safe_centers):
    print(f"Spot {i+1}: x={x:.2f} m, y={y:.2f} m, z={z:.2f} m")

# ─── Step 4: Visualize in Open3D ──────────────────────────────────────────────
o3d.visualization.draw_geometries(
    geoms,
    window_name="Safe Landing Zones (Sliding Window)",
    width=1200,
    height=800
)
