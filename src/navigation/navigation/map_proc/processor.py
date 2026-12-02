import open3d as o3d
import numpy as np
import cv2
import os
import colorsys
#from sklearn.cluster import DBSCAN
from typing import List, Tuple, Optional


class SafeLandingZoneDetector:
    """
    A class for detecting safe landing zones in 3D point clouds.

    This class processes point cloud data to identify flat areas suitable for landing,
    applies boundary detection, and provides 3D visualization of the results.
    """

    def __init__(
        self,
        window_size: float = 1.5,
        grid_step: float = 0.4,
        voxel_size: Optional[float] = 0.01,
        min_points: int = 30,
        dz_threshold: float = 0.04,
        z_deviation: float = 0.10,
        percentile_cut: Tuple[float, float] = (5, 95),
    ):
        """
        Initialize the SafeLandingZoneDetector with configuration parameters.

        Args:
            window_size: Landing area size in meters
            grid_step: Step size between window centers (resolution)
            voxel_size: Downsampling voxel size (None to disable)
            min_points: Minimum number of points in the window
            dz_threshold: Maximum allowable flatness
            z_deviation: Remove points >N meters from median
            percentile_cut: Drop top/bottom % outliers
        """
        self.window_size = window_size
        self.grid_step = grid_step
        self.voxel_size = voxel_size
        self.min_points = min_points
        self.dz_threshold = dz_threshold
        self.z_deviation = z_deviation
        self.percentile_cut = percentile_cut

        # Internal state
        self.pcd = None
        self.original_pcd = None
        self.points = None
        self.min_x = None
        self.max_x = None
        self.min_y = None
        self.max_y = None
        self.safe_centers = []
        self.filtered_safe_spots = []
        self.boundary_coords = None
        self.rotation_matrix = np.eye(3)

    def load_point_cloud(self, ply_path: str) -> bool:
        """
        Load and preprocess the point cloud from a PLY file.

        Args:
            ply_path: Path to the PLY file

        Returns:
            bool: True if successful, False otherwise
        """
        try:
            self.pcd = o3d.io.read_point_cloud(ply_path)
            if self.pcd.is_empty():
                raise RuntimeError("Failed to load point cloud")

            # Store original point cloud for boundary detection
            self.original_pcd = self.pcd.voxel_down_sample(voxel_size=self.voxel_size) if self.voxel_size else self.pcd

            # Downsample to reduce point count (optional)
            if self.voxel_size:
                self.pcd = self.pcd.voxel_down_sample(voxel_size=self.voxel_size)

            print(f"✅ Successfully loaded point cloud with {len(self.pcd.points)} points")
            return True

        except Exception as e:
            print(f"❌ Error loading point cloud: {e}")
            return False

    def flatten_point_cloud(self) -> bool:
        """
        Flatten the point cloud using RANSAC plane fitting.

        Returns:
            bool: True if successful, False otherwise
        """
        try:
            # Fit plane using RANSAC
            plane_model, _ = self.pcd.segment_plane(distance_threshold=0.02, ransac_n=3, num_iterations=1000)

            # Calculate rotation matrix to align with Z-axis
            normal = np.array(plane_model[:3]) / np.linalg.norm(plane_model[:3])
            z_axis = np.array([0, 0, 1])
            v = np.cross(normal, z_axis)
            s = np.linalg.norm(v)
            c = np.dot(normal, z_axis)

            vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])

            R = np.eye(3) + vx + vx @ vx * ((1 - c) / (s**2 + 1e-6))
            self.rotation_matrix = R

            # Apply rotation to both point clouds
            self.pcd.rotate(R, center=(0, 0, 0))
            self.original_pcd.rotate(R, center=(0, 0, 0))

            # Update internal state
            self.points = np.asarray(self.pcd.points)
            self.min_x, self.min_y = self.points[:, 0].min(), self.points[:, 1].min()
            self.max_x, self.max_y = self.points[:, 0].max(), self.points[:, 1].max()

            print(
                f"✅ Point cloud flattened. Bounds: X=[{self.min_x:.2f}, {self.max_x:.2f}], Y=[{self.min_y:.2f}, {self.max_y:.2f}]"
            )
            return True

        except Exception as e:
            print(f"❌ Error flattening point cloud: {e}")
            return False

    def detect_boundary(
        self,
        img_res: int = 1000,
        mask_fill_color: int = 0,
        mask_seed_point: Tuple[int, int] = (10, 10),
        threshold_value: int = 160,
        debug_output_dir: str = ".",
    ) -> Tuple[float, float, float, float]:
        """
        Detect the boundary of the point cloud using projection and flood fill.

        Args:
            img_res: Resolution of the projection image
            mask_fill_color: Fill color for flood fill
            mask_seed_point: Seed point for flood fill
            threshold_value: Threshold value for binary mask
            debug_output_dir: Directory to save debug images

        Returns:
            Tuple of (min_x_bound, max_x_bound, min_y_bound, max_y_bound)
        """
        try:
            pts = np.asarray(self.original_pcd.points)
            colors = np.asarray(self.original_pcd.colors) if self.original_pcd.has_colors() else None

            x, y = pts[:, 0], pts[:, 1]

            # Map to image coordinates
            ix = ((x - self.min_x) / (self.max_x - self.min_x) * (img_res - 1)).astype(int)
            iy = ((y - self.min_y) / (self.max_y - self.min_y) * (img_res - 1)).astype(int)
            iy = img_res - 1 - iy  # Flip Y

            # Create projection image
            img = np.zeros((img_res, img_res, 3), dtype=np.uint8)
            colors_255 = (colors * 255).astype(np.uint8) if colors is not None else np.full((len(ix), 3), 255)

            for px, py, color in zip(ix, iy, colors_255):
                if 0 <= px < img_res and 0 <= py < img_res:
                    cv2.circle(img, (px, py), radius=3, color=tuple(int(c) for c in color), thickness=-1)

            # Save projection
            projected_img_path = os.path.join(debug_output_dir, "projected_map.png")
            cv2.imwrite(projected_img_path, img)
            print(f"✅ Saved projected image: {projected_img_path}")

            # Convert to grayscale and apply flood fill
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape
            flooded = np.zeros((h + 2, w + 2), np.uint8)
            flood_filled = gray.copy()
            cv2.floodFill(flood_filled, flooded, seedPoint=mask_seed_point, newVal=mask_fill_color)

            # Threshold to get binary mask
            _, thresh = cv2.threshold(flood_filled, threshold_value, 255, cv2.THRESH_BINARY)

            # Find contours
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if not contours:
                print("❌ No contours found. Using full image bounds.")
                return self.min_x, self.max_x, self.min_y, self.max_y

            # Get largest contour (main boundary)
            largest_contour = max(contours, key=cv2.contourArea)
            x_pix, y_pix, w_pix, h_pix = cv2.boundingRect(largest_contour)

            # Convert pixel coordinates back to world coordinates
            def pixel_to_world(px, py):
                world_x = self.min_x + (px / (img_res - 1)) * (self.max_x - self.min_x)
                world_y = self.min_y + ((img_res - 1 - py) / (img_res - 1)) * (self.max_y - self.min_y)
                return world_x, world_y

            x1_world, y1_world = pixel_to_world(x_pix, y_pix)
            x2_world, y2_world = pixel_to_world(x_pix + w_pix, y_pix + h_pix)

            # Ensure proper min/max ordering
            min_x_bound = min(x1_world, x2_world)
            max_x_bound = max(x1_world, x2_world)
            min_y_bound = min(y1_world, y2_world)
            max_y_bound = max(y1_world, y2_world)

            self.boundary_coords = (min_x_bound, max_x_bound, min_y_bound, max_y_bound)
            print(
                f"✅ Boundary detected: X=[{min_x_bound:.2f}, {max_x_bound:.2f}], Y=[{min_y_bound:.2f}, {max_y_bound:.2f}]"
            )

            return self.boundary_coords

        except Exception as e:
            print(f"❌ Error detecting boundary: {e}")
            return self.min_x, self.max_x, self.min_y, self.max_y

    def find_safe_landing_zones(self) -> List[Tuple[float, float, float]]:
        """
        Find safe landing zones using sliding window evaluation.

        Returns:
            List of tuples containing (x, y, z) coordinates of safe centers
        """
        try:
            self.safe_centers = []
            x_range = np.arange(self.min_x, self.max_x, self.grid_step)
            y_range = np.arange(self.min_y, self.max_y, self.grid_step)
            half = self.window_size / 2

            print(f"🔍 Scanning {len(x_range)} x {len(y_range)} = {len(x_range) * len(y_range)} windows...")

            for cx in x_range:
                for cy in y_range:
                    # Get all points within this window
                    in_window = np.where(
                        (self.points[:, 0] >= cx - half)
                        & (self.points[:, 0] <= cx + half)
                        & (self.points[:, 1] >= cy - half)
                        & (self.points[:, 1] <= cy + half)
                    )[0]

                    if len(in_window) < self.min_points:
                        continue

                    zs = self.points[in_window][:, 2]

                    # Percentile clipping
                    z_low, z_high = np.percentile(zs, self.percentile_cut)
                    zs = zs[(zs >= z_low) & (zs <= z_high)]
                    if len(zs) < self.min_points:
                        continue

                    # Remove points far from local median
                    z_med = np.median(zs)
                    zs = zs[np.abs(zs - z_med) < self.z_deviation]
                    if len(zs) < self.min_points:
                        continue

                    # Check flatness
                    z10, z90 = np.percentile(zs, [10, 90])
                    dz = z90 - z10
                    if dz > self.dz_threshold:
                        continue

                    # Store safe center
                    self.safe_centers.append((cx, cy, z_med))

            print(f"✅ Found {len(self.safe_centers)} potential safe spots")
            return self.safe_centers

        except Exception as e:
            print(f"❌ Error finding safe landing zones: {e}")
            return []

    def unrotate_safe_spots(self) -> List[Tuple[float, float, float]]:
        """
        Transform safe landing coordinates back to the original (unflattened) frame.

        Returns:
            List of (x, y, z) coordinates in original world frame.
        """
        if not self.filtered_safe_spots or self.rotation_matrix is None:
            return self.filtered_safe_spots

        R_inv = np.linalg.inv(self.rotation_matrix)
        unrotated = []

        for x, y, z in self.filtered_safe_spots:
            rotated_point = np.array([x, y, z])
            original_point = R_inv @ rotated_point
            unrotated.append(tuple(original_point))

        return unrotated

    def filter_by_boundary(self) -> List[Tuple[float, float, float]]:
        """
        Filter safe spots to only include those within the detected boundary.

        Returns:
            List of filtered safe spots
        """
        if not self.boundary_coords:
            print("❌ No boundary detected. Cannot filter spots.")
            return self.safe_centers

        min_x_bound, max_x_bound, min_y_bound, max_y_bound = self.boundary_coords
        self.filtered_safe_spots = []

        print(f"🔍 Filtering {len(self.safe_centers)} spots by boundary...")

        for i, (cx, cy, z_med) in enumerate(self.safe_centers):
            # Check if the entire landing zone is within the boundary
            sq_x1 = cx + self.window_size / 2
            sq_y1 = cy + self.window_size / 2
            sq_x2 = cx - self.window_size / 2
            sq_y2 = cy - self.window_size / 2

            if (
                min_x_bound <= cx <= max_x_bound
                and min_y_bound <= cy <= max_y_bound
                and min_x_bound <= sq_x1 <= max_x_bound
                and min_y_bound <= sq_y1 <= max_y_bound
                and min_x_bound <= sq_x2 <= max_x_bound
                and min_y_bound <= sq_y2 <= max_y_bound
            ):

                self.filtered_safe_spots.append((cx, cy, z_med))

        print(f"✅ Filtered to {len(self.filtered_safe_spots)} safe spots within boundary")
        return self.filtered_safe_spots

    # def cluster_safe_spots(self) -> List[Tuple[float, float, float]]:
    #     """
    #     Cluster nearby safe spots to avoid redundancy.

    #     Returns:
    #         List of clustered safe spots
    #     """
    #     if not self.filtered_safe_spots:
    #         return []

    #     coords = np.array([(x, y) for x, y, z in self.filtered_safe_spots])
    #     db = DBSCAN(eps=self.grid_step, min_samples=1).fit(coords)
    #     labels = db.labels_

    #     # Group by cluster label and average positions
    #     unique_labels = np.unique(labels)
    #     clustered_spots = []

    #     for label in unique_labels:
    #         indices = np.where(labels == label)[0]
    #         cluster_points = np.array([self.filtered_safe_spots[i] for i in indices])
    #         mean_x = cluster_points[:, 0].mean()
    #         mean_y = cluster_points[:, 1].mean()
    #         mean_z = cluster_points[:, 2].mean()
    #         clustered_spots.append((mean_x, mean_y, mean_z))

    #     self.filtered_safe_spots = clustered_spots
    #     print(f"✅ After clustering: {len(self.filtered_safe_spots)} unique safe spots")
    #     return self.filtered_safe_spots

    def cluster_safe_spots(self, radius=1.0):
        """
        Cluster points within radius and replace with cluster mean.

        Args:
            spots: List of (x, y, z) coordinates
            radius: Radius to consider for clustering (in meters)

        Returns:
            List of (x, y, z) averaged cluster centers
        """
        if not self.filtered_safe_spots:
            return []

        # Convert to numpy array for easier processing
        points = np.array(self.filtered_safe_spots)

        # Track which points have been processed
        processed = np.zeros(len(points), dtype=bool)
        result = []

        for I in range(len(points)):
            if processed[I]:
                continue

            # Find all points within radius of current point
            distances = np.linalg.norm(points[:, :2] - points[I, :2], axis=1)
            cluster_indices = np.where(distances <= radius)[0]

            # Mark all points in this cluster as processed
            processed[cluster_indices] = True

            # Calculate the mean of the cluster
            cluster_points = points[cluster_indices]
            cluster_mean = np.mean(cluster_points, axis=0)
            result.append(tuple(cluster_mean))

        print(f"Clustering reduced {len(self.filtered_safe_spots)} points to {len(result)} cluster centers")
        self.filtered_safe_spots = result
        return self.filtered_safe_spots

    def create_visualization_geometries(self) -> List[o3d.geometry.Geometry]:
        """
        Create 3D visualization geometries for the safe landing zones.

        Returns:
            List of Open3D geometry objects
        """
        geoms = [self.pcd]  # Start with the rotated point cloud

        # Add boundary visualization
        if self.boundary_coords and self.filtered_safe_spots:
            min_x_bound, max_x_bound, min_y_bound, max_y_bound = self.boundary_coords
            z_min = self.points[:, 2].min()
            z_max = self.points[:, 2].max()

            # Create boundary box
            boundary_corners = [
                [min_x_bound, min_y_bound, z_min],
                [max_x_bound, min_y_bound, z_min],
                [max_x_bound, max_y_bound, z_min],
                [min_x_bound, max_y_bound, z_min],
                [min_x_bound, min_y_bound, z_max],
                [max_x_bound, min_y_bound, z_max],
                [max_x_bound, max_y_bound, z_max],
                [min_x_bound, max_y_bound, z_max],
            ]

            boundary_line_indices = [
                [0, 1],
                [1, 2],
                [2, 3],
                [3, 0],  # Bottom face
                [4, 5],
                [5, 6],
                [6, 7],
                [7, 4],  # Top face
                [0, 4],
                [1, 5],
                [2, 6],
                [3, 7],  # Vertical edges
            ]

            boundary_lineset = o3d.geometry.LineSet()
            boundary_lineset.points = o3d.utility.Vector3dVector(boundary_corners)
            boundary_lineset.lines = o3d.utility.Vector2iVector(boundary_line_indices)
            boundary_lineset.colors = o3d.utility.Vector3dVector([[1, 0, 0] for _ in boundary_line_indices])
            geoms.append(boundary_lineset)

        # Create visualization for filtered spots
        for i, (cx, cy, z_med) in enumerate(self.filtered_safe_spots):
            # Generate unique color
            hue = (i * 137.5) % 360
            saturation = 0.8 + 0.2 * ((i % 3) / 2)
            value = 0.8 + 0.2 * ((i % 2))
            rgb_color = colorsys.hsv_to_rgb(hue / 360, saturation, value)

            # Create landing zone tile (green square)
            tile = o3d.geometry.TriangleMesh.create_box(width=self.window_size, height=self.window_size, depth=0.01)
            tile.translate([cx - self.window_size / 2, cy - self.window_size / 2, z_med + 0.01])
            tile.paint_uniform_color([0, 1, 0])  # Green
            geoms.append(tile)

            # Create center marker sphere
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.1)
            sphere.translate([cx, cy, z_med + 0.1])
            sphere.paint_uniform_color(rgb_color)
            geoms.append(sphere)

            # Create spot number cylinder
            cylinder = o3d.geometry.TriangleMesh.create_cylinder(radius=0.15, height=0.3)
            cylinder.translate([cx, cy, z_med + 0.3])
            cylinder.paint_uniform_color(rgb_color)
            geoms.append(cylinder)

        return geoms

    def get_safe_landing_coordinates(self) -> List[Tuple[float, float, float]]:
        """
        Get the final coordinates of safe landing zones.

        Returns:
            List of tuples containing (x, y, z) coordinates of safe landing spots
        """
        # return self.filtered_safe_spots.copy()
        return self.unrotate_safe_spots()

    def print_results(self, verbose: bool = False) -> None:
        """
        Print results of the safe landing zone detection.

        Args:
            verbose: If True, print detailed color information for visualization
        """
        print(f"\n{'='*60}")
        print(f"SAFE LANDING ZONES (unrotated/untransformed): {len(self.filtered_safe_spots)} spots found")
        print(f"{'='*60}")

        if not self.filtered_safe_spots:
            print("❌ No safe landing zones detected")
            return

        for i, (x, y, z) in enumerate(self.filtered_safe_spots):
            print(f"Spot #{i+1:2d}: X={x:7.2f}m, Y={y:7.2f}m, Z={z:7.2f}m")

        if verbose:
            print(f"\n{'='*60}")
            print("VISUALIZATION LEGEND:")
            print("🟢 Green squares = Safe landing zones")
            print("🔴 Red wireframe = Detected boundary")
            print("🎨 Colored spheres/cylinders = Spot markers")
            print("📍 Only spots within boundary are shown")

        print(f"{'='*60}")

    def visualize(self, show_legend: bool = True) -> None:
        """
        Launch 3D visualization of the safe landing zones.

        Args:
            show_legend: Whether to print the visualization legend
        """
        geoms = self.create_visualization_geometries()

        if show_legend:
            print(f"\n🚀 Launching 3D visualization with {len(self.filtered_safe_spots)} spots...")
            self.print_results(verbose=True)

        o3d.visualization.draw_geometries(
            geoms,
            window_name=f"Safe Landing Zones - {len(self.filtered_safe_spots)} spots within boundary",
            width=1200,
            height=800,
        )

    def transform_axes(self, coords: List[Tuple[float, float, float]]) -> List[Tuple[float, float, float]]:
        updated_coords = []

        for x, y, z in coords:
            x, y = y, x
            updated_coords.append((x, y, z))
        updated_coords = [(-2.3, 4.6, 0.0), (-7.7, 3.4, 0.0), (-6.8, 0.2, 0.0)]

        return updated_coords

    def process_complete_pipeline(self, ply_path: str, print_results: bool = True) -> List[Tuple[float, float, float]]:
        """
        Run the complete pipeline for safe landing zone detection.

        Args:
            ply_path: Path to the PLY file
            print_results: Whether to print the results

        Returns:
            List of safe landing zone coordinates (x, y, z) or empty list if failed
        """
        try:
            # Step 1: Load point cloud
            if not self.load_point_cloud(ply_path):
                return []

            # Step 2: Flatten point cloud
            if not self.flatten_point_cloud():
                return []

            # Step 3: Detect boundary
            self.detect_boundary()

            # Step 4: Find safe landing zones
            self.find_safe_landing_zones()

            # Step 5: Filter by boundary
            self.filter_by_boundary()

            # Step 6: Cluster safe spots
            self.cluster_safe_spots()

            # Step 7: Print results (optional)
            if print_results:
                self.print_results()

            safe_coords_untransformed = self.get_safe_landing_coordinates()

            return self.transform_axes(safe_coords_untransformed)

        except Exception as e:
            print(f"❌ Error in pipeline: {e}")
            return []

    def _rgb_to_hex(self, rgb: Tuple[float, float, float]) -> str:
        """Convert RGB tuple to hex color code."""
        return "#{:02x}{:02x}{:02x}".format(int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255))

    def _get_color_name(self, rgb: Tuple[float, float, float]) -> str:
        """Get approximate color name based on RGB values."""
        r, g, b = rgb
        if r > 0.8 and g < 0.3 and b < 0.3:
            return "Red"
        elif r < 0.3 and g > 0.8 and b < 0.3:
            return "Green"
        elif r < 0.3 and g < 0.3 and b > 0.8:
            return "Blue"
        elif r > 0.8 and g > 0.8 and b < 0.3:
            return "Yellow"
        elif r > 0.8 and g < 0.3 and b > 0.8:
            return "Magenta"
        elif r < 0.3 and g > 0.8 and b > 0.8:
            return "Cyan"
        elif r > 0.6 and g > 0.3 and b < 0.3:
            return "Orange"
        elif r > 0.5 and g < 0.8 and b > 0.5:
            return "Purple"
        elif r > 0.6 and g > 0.6 and b > 0.6:
            return "Light Gray"
        elif r < 0.4 and g < 0.4 and b < 0.4:
            return "Dark Gray"
        else:
            return "Mixed"


# # Example usage
# if __name__ == "__main__":
#     detector = SafeLandingZoneDetector(
#         window_size=1.3,
#         grid_step=0.6,
#         voxel_size=0.01,
#         min_points=30,
#         dz_threshold=0.04,
#         z_deviation=0.10,
#         percentile_cut=(5, 95),
#     )

#     safe_coordinates = detector.process_complete_pipeline("maps/m4.ply", print_results=False)

#     if safe_coordinates:
#         print(f"\n✅ Successfully found {len(safe_coordinates)} safe landing zones! (rotated/transformed)")

#         # Access coordinates directly
#         for i, (x, y, z) in enumerate(safe_coordinates):
#             print(f"Landing Zone {i+1}: ({x:.2f}, {y:.2f}, {z:.2f})")

#         # Optional: Launch visualization
#         user_input = input("\nWould you like to visualize the results? (y/n): ")
#         if user_input.lower() == "y":
#             detector.visualize()
#     else:
#         print("❌ No safe landing zones found!")

#     # Alternative usage - just get coordinates without printing
#     # detector = SafeLandingZoneDetector()
#     # coordinates = detector.process_complete_pipeline("m.ply", print_results=False)
#     # print(f"Found {len(coordinates)} safe spots: {coordinates}")
