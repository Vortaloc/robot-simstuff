"""Visualize multi-object masks and tracks in a fixed world frame."""

import importlib
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Point
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2
from std_msgs.msg import Header
from visualization_msgs.msg import Marker, MarkerArray

from .geometry import cloud_message, project_depth
from .scan_data import load_scan_intrinsics, scan_frames, transform_points, _package_config_path


BOX_EDGES = (
    (0, 1), (1, 3), (3, 2), (2, 0),
    (4, 5), (5, 7), (7, 6), (6, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
LIME_BGR = (0, 255, 0)
LIME_RGBA = (0.0, 1.0, 0.0, 1.0)
MAGENTA_BGR = (255, 0, 255)
MAGENTA_RGBA = (1.0, 0.0, 1.0, 1.0)


def make_blob_detector(min_area=300):
    """Create the pre-built detector used for the classroom comparison."""
    parameters = cv2.SimpleBlobDetector_Params()
    parameters.minThreshold = 1
    parameters.maxThreshold = 256
    parameters.filterByColor = True
    parameters.blobColor = 255
    parameters.filterByArea = True
    parameters.minArea = float(min_area)
    parameters.maxArea = 50000.0
    parameters.filterByCircularity = False
    parameters.filterByConvexity = False
    parameters.filterByInertia = False
    return cv2.SimpleBlobDetector_create(parameters)


def draw_dotted_circle(image, center, radius, color, spacing=6.0):
    """Draw a sparse one-pixel circle that remains readable over the RGB feed."""
    dot_count = max(12, int(round((2.0 * np.pi * radius) / spacing)))
    for angle in np.linspace(0.0, 2.0 * np.pi, dot_count, endpoint=False):
        point = (
            int(round(center[0] + radius * np.cos(angle))),
            int(round(center[1] + radius * np.sin(angle))),
        )
        cv2.circle(image, point, 0, color, -1, cv2.LINE_8)


class ScanObjectVisualizer2(Node):
    def __init__(self):
        super().__init__("scan_object_visualizer2")
        self.declare_parameter("bag_path", "")
        self.declare_parameter("algorithm_module", "workspace.scan_algorithms")
        self.declare_parameter("world_frame", "odom")
        self.declare_parameter("rate_hz", 6.0)
        self.declare_parameter("loop", True)
        self.declare_parameter("scene_stride", 8)
        self.declare_parameter("mask_stride", 3)
        self.declare_parameter("max_depth", 1.5)
        self.declare_parameter("depth_scale", -1.0)
        self.declare_parameter("min_area", 1500)
        self.declare_parameter("track_distance", 0.10)

        bag_path = str(self.get_parameter("bag_path").value).strip()
        if not bag_path:
            raise ValueError("Set the required bag_path launch argument")
        self.bag_path = Path(bag_path).expanduser()
        if not self.bag_path.exists():
            raise FileNotFoundError(f"Moving-camera bag does not exist: {self.bag_path}")

        self.algorithm_module_name = str(self.get_parameter("algorithm_module").value)
        self.algorithms = importlib.import_module(self.algorithm_module_name)
        required = (
            "make_colored_mask", "clean_colored_mask",
            "extract_colored_components", "associate_detections",
        )
        if not getattr(self.algorithms, "IMPLEMENTED", False) or not all(
            callable(getattr(self.algorithms, name, None)) for name in required
        ):
            raise RuntimeError(
                f"Algorithm module {self.algorithm_module_name!r} is incomplete. "
                "Complete the moving-camera notebook and run its export cell."
            )

        depth_scale_parameter = float(self.get_parameter("depth_scale").value)
        self.intrinsics = load_scan_intrinsics(
            self.bag_path,
            depth_scale=None if depth_scale_parameter <= 0.0 else depth_scale_parameter,
            config_path=_package_config_path("realsense_config.yaml"),
        )
        self.world_frame = str(self.get_parameter("world_frame").value)
        self.scene_stride = max(1, int(self.get_parameter("scene_stride").value))
        self.mask_stride = max(1, int(self.get_parameter("mask_stride").value))
        self.max_depth = float(self.get_parameter("max_depth").value)
        self.min_area = max(1, int(self.get_parameter("min_area").value))
        self.track_distance = float(self.get_parameter("track_distance").value)
        self.loop = bool(self.get_parameter("loop").value)

        self.bridge = CvBridge()
        self.overlay_pub = self.create_publisher(Image, "~/overlay_image", 2)
        self.scene_cloud_pub = self.create_publisher(PointCloud2, "~/scene_cloud", 2)
        self.mask_cloud_pub = self.create_publisher(PointCloud2, "~/masked_cloud", 2)
        self.marker_pub = self.create_publisher(MarkerArray, "~/markers", 2)
        self.blob_marker_pub = self.create_publisher(MarkerArray, "~/blob_markers", 2)
        self.blob_detector = make_blob_detector(self.min_area)

        self.reader = scan_frames(self.bag_path, config_path=_package_config_path("realsense_config.yaml"), pose_path=_package_config_path("realsense_camera_poses.yaml"))
        self.tracks = {}
        self.next_track_id = 0
        rate_hz = max(0.5, float(self.get_parameter("rate_hz").value))
        self.timer = self.create_timer(1.0 / rate_hz, self.publish_next)
        self.get_logger().info(
            f"Replaying moving-camera scan from {self.bag_path}; "
            f"algorithms={self.algorithm_module_name}"
        )

    def reset(self):
        self.reader = scan_frames(self.bag_path, config_path=_package_config_path("realsense_config.yaml"), pose_path=_package_config_path("realsense_camera_poses.yaml"))
        self.tracks.clear()
        self.next_track_id = 0

    def next_frame(self):
        try:
            return next(self.reader)
        except StopIteration:
            if not self.loop:
                self.timer.cancel()
                self.get_logger().info("Moving-camera scan complete")
                return None
            self.reset()
            return next(self.reader)

    def build_detection(self, color, depth, pose, mask):
        xyz, u_pixels, v_pixels = project_depth(
            depth,
            self.intrinsics["fx"], self.intrinsics["fy"],
            self.intrinsics["cx"], self.intrinsics["cy"],
            self.intrinsics["depth_scale"], stride=self.mask_stride,
            mask=mask, max_depth=self.max_depth,
        )
        if len(xyz) < 20:
            return None
        world = transform_points(xyz, pose)
        rgb = color[v_pixels, u_pixels, ::-1]
        pixels = color[mask > 0]
        median_bgr = np.median(pixels, axis=0).astype(np.uint8)
        rgba = (
            float(median_bgr[2]) / 255.0,
            float(median_bgr[1]) / 255.0,
            float(median_bgr[0]) / 255.0,
            1.0,
        )
        return {
            "mask": mask,
            "world": world,
            "rgb": rgb,
            "center": np.median(world, axis=0).astype(np.float32),
            "minimum": np.percentile(world, 5, axis=0).astype(np.float32),
            "maximum": np.percentile(world, 95, axis=0).astype(np.float32),
            "bgr": tuple(int(value) for value in median_bgr),
            "rgba": rgba,
        }

    def update_tracks(self, detections):
        previous = {track_id: track["center"] for track_id, track in self.tracks.items()}
        centers = [item["center"] for item in detections]
        assignments = self.algorithms.associate_detections(
            previous, centers, self.track_distance
        )
        for detection, track_id in zip(detections, assignments):
            if track_id is None:
                track_id = self.next_track_id
                self.next_track_id += 1
                self.tracks[track_id] = {
                    "center": detection["center"],
                    "trail": [],
                    "rgba": detection["rgba"],
                }
            track = self.tracks[track_id]
            track["center"] = detection["center"]
            track["rgba"] = detection["rgba"]
            track["trail"].append(detection["center"])
            track["trail"] = track["trail"][-60:]
            detection["track_id"] = track_id

    def publish_next(self):
        frame = self.next_frame()
        if frame is None:
            return
        color, depth, pose = frame["color"], frame["depth"], frame["pose"]

        raw_mask = self.algorithms.make_colored_mask(color, 150)
        clean_mask = self.algorithms.clean_colored_mask(raw_mask, 5)
        component_masks = self.algorithms.extract_colored_components(clean_mask, self.min_area)
        blob_keypoints = sorted(
            self.blob_detector.detect(clean_mask),
            key=lambda keypoint: (float(keypoint.pt[0]), float(keypoint.pt[1])),
        )
        detections = []
        for mask in component_masks:
            detection = self.build_detection(color, depth, pose, mask)
            if detection is not None:
                detections.append(detection)
        self.update_tracks(detections)

        header = Header(stamp=self.get_clock().now().to_msg(), frame_id=self.world_frame)
        scene_xyz, scene_u, scene_v = project_depth(
            depth,
            self.intrinsics["fx"], self.intrinsics["fy"],
            self.intrinsics["cx"], self.intrinsics["cy"],
            self.intrinsics["depth_scale"], stride=self.scene_stride,
            max_depth=self.max_depth,
        )
        scene_world = transform_points(scene_xyz, pose)
        scene_rgb = color[scene_v, scene_u, ::-1]
        self.scene_cloud_pub.publish(cloud_message(header, scene_world, scene_rgb))

        if detections:
            object_world = np.concatenate([item["world"] for item in detections], axis=0)
            object_rgb = np.concatenate([item["rgb"] for item in detections], axis=0)
        else:
            object_world = np.empty((0, 3), dtype=np.float32)
            object_rgb = np.empty((0, 3), dtype=np.uint8)
        self.mask_cloud_pub.publish(cloud_message(header, object_world, object_rgb))

        overlay = color.copy()
        tint = color.copy()
        for detection in detections:
            mask = detection["mask"]
            tint[mask > 0] = detection["bgr"]
        overlay = cv2.addWeighted(overlay, 0.68, tint, 0.32, 0)
        for detection in detections:
            x, y, width, height = cv2.boundingRect(detection["mask"])
            cv2.rectangle(
                overlay, (x, y), (x + width - 1, y + height - 1), LIME_BGR, 1
            )
            label = f"ID {detection['track_id']}"
            label_y = y - 5 if y >= 16 else y + 13
            cv2.putText(
                overlay, label, (x + 2, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                0.42, (0, 0, 0), 3, cv2.LINE_AA,
            )
            cv2.putText(
                overlay, label, (x + 2, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                0.42, LIME_BGR, 1, cv2.LINE_AA,
            )
        for blob_index, keypoint in enumerate(blob_keypoints):
            center = tuple(int(round(value)) for value in keypoint.pt)
            radius = max(2, int(round(keypoint.size / 2.0)))
            draw_dotted_circle(overlay, center, radius, MAGENTA_BGR)
            label_position = (center[0] + 3, max(13, center[1] - radius - 3))
            label = f"B{blob_index}"
            cv2.putText(
                overlay, label, label_position, cv2.FONT_HERSHEY_SIMPLEX,
                0.38, (0, 0, 0), 3, cv2.LINE_AA,
            )
            cv2.putText(
                overlay, label, label_position, cv2.FONT_HERSHEY_SIMPLEX,
                0.38, MAGENTA_BGR, 1, cv2.LINE_AA,
            )
        overlay_msg = self.bridge.cv2_to_imgmsg(overlay, encoding="bgr8")
        overlay_msg.header = Header(stamp=header.stamp, frame_id=self.intrinsics["frame_id"])
        self.overlay_pub.publish(overlay_msg)
        self.marker_pub.publish(self.make_markers(header, detections))
        blob_geometry = [
            geometry for keypoint in blob_keypoints
            if (geometry := self.blob_geometry(keypoint, clean_mask, depth, pose)) is not None
        ]
        self.blob_marker_pub.publish(self.make_blob_markers(header, blob_geometry))

    def blob_geometry(self, keypoint, mask, depth, pose):
        """Project an approximate blob circle using robust nearby masked depth."""
        u, v = (float(keypoint.pt[0]), float(keypoint.pt[1]))
        sample_radius = int(np.clip(round(keypoint.size * 0.30), 4, 30))
        sample = np.zeros(mask.shape, dtype=np.uint8)
        cv2.circle(sample, (int(round(u)), int(round(v))), sample_radius, 255, -1)
        valid = (sample > 0) & (mask > 0)
        depth_m = depth.astype(np.float32) * self.intrinsics["depth_scale"]
        valid &= (depth_m > 0.05) & (depth_m < self.max_depth)
        values = depth_m[valid]
        if len(values) < 10:
            return None
        z = float(np.median(values))
        camera_center = np.asarray([[
            (u - self.intrinsics["cx"]) * z / self.intrinsics["fx"],
            (v - self.intrinsics["cy"]) * z / self.intrinsics["fy"],
            z,
        ]], dtype=np.float32)
        world_center = transform_points(camera_center, pose)[0]
        focal_length = 0.5 * (self.intrinsics["fx"] + self.intrinsics["fy"])
        radius_m = float(np.clip(0.5 * keypoint.size * z / focal_length, 0.006, 0.16))
        return world_center, radius_m

    @staticmethod
    def point(values):
        return Point(x=float(values[0]), y=float(values[1]), z=float(values[2]))

    def line_marker(self, header, marker_id, namespace, points, color, width):
        marker = Marker(
            header=header, ns=namespace, id=marker_id,
            type=Marker.LINE_STRIP, action=Marker.ADD,
        )
        marker.scale.x = width
        marker.color.r, marker.color.g, marker.color.b, marker.color.a = color
        marker.points = [self.point(value) for value in points]
        return marker

    def make_markers(self, header, detections):
        markers = [Marker(header=header, action=Marker.DELETEALL)]
        for track_id, track in self.tracks.items():
            if track["trail"]:
                markers.append(self.line_marker(
                    header, track_id, "object_tracks", track["trail"],
                    track["rgba"], 0.002,
                ))

        for detection in detections:
            track_id = detection["track_id"]
            minimum, maximum = detection["minimum"], detection["maximum"]
            corners = np.asarray([
                [x, y, z]
                for z in (minimum[2], maximum[2])
                for y in (minimum[1], maximum[1])
                for x in (minimum[0], maximum[0])
            ])
            box = Marker(
                header=header, ns="object_boxes", id=track_id,
                type=Marker.LINE_LIST, action=Marker.ADD,
            )
            box.scale.x = 0.0015
            box.color.r, box.color.g, box.color.b, box.color.a = LIME_RGBA
            box.points = [self.point(corners[index]) for edge in BOX_EDGES for index in edge]
            markers.append(box)

            sphere = Marker(
                header=header, ns="object_centers", id=track_id,
                type=Marker.SPHERE, action=Marker.ADD,
            )
            sphere.pose.position = self.point(detection["center"])
            sphere.pose.orientation.w = 1.0
            sphere.scale.x = sphere.scale.y = sphere.scale.z = 0.014
            sphere.color.r, sphere.color.g, sphere.color.b, sphere.color.a = detection["rgba"]
            markers.append(sphere)
        return MarkerArray(markers=markers)

    def make_blob_markers(self, header, blob_geometry):
        """Draw each approximate blob as three thin dashed orthogonal circles."""
        markers = [Marker(header=header, action=Marker.DELETEALL)]
        angles = np.linspace(0.0, 2.0 * np.pi, 65)
        for blob_index, (center, radius) in enumerate(blob_geometry):
            marker = Marker(
                header=header, ns="simpleblob_circles", id=blob_index,
                type=Marker.LINE_LIST, action=Marker.ADD,
            )
            marker.scale.x = 0.0008
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = MAGENTA_RGBA
            segments = []
            for axis_pair in ((0, 1), (0, 2), (1, 2)):
                ring = []
                for angle in angles:
                    point = np.asarray(center, dtype=float).copy()
                    point[axis_pair[0]] += radius * np.cos(angle)
                    point[axis_pair[1]] += radius * np.sin(angle)
                    ring.append(point)
                for segment_index in range(0, len(ring) - 1, 2):
                    segments.extend((
                        self.point(ring[segment_index]),
                        self.point(ring[segment_index + 1]),
                    ))
            marker.points = segments
            markers.append(marker)
        return MarkerArray(markers=markers)


def main(args=None):
    rclpy.init(args=args)
    node = ScanObjectVisualizer2()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
