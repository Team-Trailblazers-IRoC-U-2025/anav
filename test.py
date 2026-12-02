import open3d as o3d
import numpy as np
from shapely.geometry import Point, MultiLineString
from shapely.ops import polygonize
from scipy.spatial import Delaunay

# ─── Parameters ───────────────────────────────────────────────────────────────
PLY_PATH        = "maps/m4.ply"
WINDOW_SIZE     = 1.4
GRID_STEP       = 0.4
VOXEL_SIZE      = 0.01
MIN_POINTS      = 30
DZ_THRESHOLD    = 0.035
Z_DEVIATION     = 0.10
PERCENTILE_CUT  = (5, 95)
PLANE_TOLERANCE = 0.035      # How far a point can be from plane to be 'inlier'
ALPHA           = 0.7        # Tighter = lower, looser = higher (0.5–1.0 range)

# ─── Load and Preprocess ──────────────────────────────────────────────────────
pcd = o3d.io.read_point_cloud(PLY_PATH)
if pcd.is_empty():
    raise RuntimeError("Failed to load point cloud")

if VOXEL_SIZE:
    pcd = pcd.voxel_down_sample(voxel_size=VOXEL_SIZE)

# ─── Flatten Map ──────────────────────────────────────────────────────────────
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

# ─── Extract Flat Plane Inliers ───────────────────────────────────────────────
zs = points[:, 2]
plane_mask = np.abs(zs - np.median(zs)) < PLANE_TOLERANCE
flat_xy = points[plane_mask][:, :2]

# ─── Build Concave Polygon (α-shape) ──────────────────────────────────────────
def alpha_shape(points, alpha):
    if len(points) < 4:
        return None
    tri = Delaunay(points)
    edges = set()
    for ia, ib, ic in tri.simplices:
        pa, pb, pc = points[ia], points[ib], points[ic]
        a, b, c = np.linalg.norm(pa - pb), np.linalg.norm(pb - pc), np.linalg.norm(pc - pa)
        s = (a + b + c) / 2.0
        area = max(s * (s - a) * (s - b) * (s - c), 0)
        if area == 0:
            continue
        circum_r = a * b * c / (4.0 * np.sqrt(area))
        if circum_r < 1.0 / alpha:
            edges.update([(ia, ib), (ib, ic), (ic, ia)])
    edge_lines = [((points[i][0], points[i][1]), (points[j][0], points[j][1])) for i, j in edges]
    m = MultiLineString(edge_lines)
    polys = list(polygonize(m))
    return max(polys, key=lambda p: p.area) if polys else None

arena_polygon = alpha_shape(flat_xy, ALPHA)
if arena_polygon is None:
    raise RuntimeError("Failed to create arena polygon")

# ─── Sliding Window ───────────────────────────────────────────────────────────
safe_centers = []
geoms = [pcd]

xy = points[:, :2]
min_x, min_y = xy.min(axis=0)
max_x, max_y = xy.max(axis=0)
half = WINDOW_SIZE / 2

x_range = np.arange(min_x, max_x, GRID_STEP)
y_range = np.arange(min_y, max_y, GRID_STEP)

for cx in x_range:
    for cy in y_range:
        if not arena_polygon.contains(Point(cx, cy)):
            continue

        # Select points in window
        in_window = np.where(
            (points[:, 0] >= cx - half) & (points[:, 0] <= cx + half) &
            (points[:, 1] >= cy - half) & (points[:, 1] <= cy + half)
        )[0]

        if len(in_window) < MIN_POINTS:
            continue

        zs = points[in_window][:, 2]

        # Filter outliers
        z_low, z_high = np.percentile(zs, PERCENTILE_CUT)
        zs = zs[(zs >= z_low) & (zs <= z_high)]
        if len(zs) < MIN_POINTS:
            continue

        z_med = np.median(zs)
        zs = zs[np.abs(zs - z_med) < Z_DEVIATION]
        if len(zs) < MIN_POINTS:
            continue

        z10, z90 = np.percentile(zs, [10, 90])
        dz = z90 - z10
        if dz > DZ_THRESHOLD:
            continue

        # Mark safe
        safe_centers.append((cx, cy, z_med))
        tile = o3d.geometry.TriangleMesh.create_box(WINDOW_SIZE, WINDOW_SIZE, 0.01)
        tile.translate([cx - half, cy - half, z_med + 0.01])
        tile.paint_uniform_color([0, 1, 0])
        geoms.append(tile)

# ─── Output ───────────────────────────────────────────────────────────────────
print(f"\n✅ Detected {len(safe_centers)} safe landing zones.\n")
for i, (x, y, z) in enumerate(safe_centers):
    print(f"Spot {i+1}: x={x:.2f} m, y={y:.2f} m, z={z:.2f} m")

o3d.visualization.draw_geometries(
    geoms,
    window_name="Safe Landing Zones (RANSAC Masked)",
    width=1200,
    height=800
)
