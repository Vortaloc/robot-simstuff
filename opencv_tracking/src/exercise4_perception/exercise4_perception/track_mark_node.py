"""Visualize multi-object masks and tracks with a fixed camera position."""

import importlib
from pathlib import Path

import cv2
import numpy as np
import rclpy
import yaml
from cv_bridge import CvBridge
from geometry_msgs.msg import Point
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2
from std_msgs.msg import Header
from visualization_msgs.msg import Marker, MarkerArray
from ament_index_python.packages import get_package_share_directory

from .bag_reader import get_camera_info, image_pairs
from .geometry import cloud_message, project_depth


BOX_EDGES = (
    (0, 1), (1, 3), (3, 2), (2, 0),
    (4, 5), (5, 7), (7, 6), (6, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
CYAN_BGR = (250, 250, 0)
CYAN_RGBA = (0.0, 1.0, 1.0, 1.0)

class MovingObjectVisualizer(Node):
    def __init__(self):
        super().__init__("moving_object_visualizer")
        default_config = Path(get_package_share_directory("exercise4_perception")) / "config" / "realsense_config.yaml"
        self.declare_parameter("bag_path", "")
        self.declare_parameter("config_path", str(default_config))
        self.declare_parameter("algorithm_module", "workspace.scan_algorithms")
        self.declare_parameter("cam_frame", "odom")
        self.declare_parameter("rate_hz", 15.0)
        self.declare_parameter("loop", True)
        self.declare_parameter("scene_stride", 8)
        self.declare_parameter("mask_stride", 3)
        self.declare_parameter("max_depth", 0.8)
        self.declare_parameter("min_area", 1800)
        self.declare_parameter("track_distance", 0.03)

        bag_path = str(self.get_parameter("bag_path").value).strip()
        self.bag_path = Path(bag_path).expanduser()

        algorithm_module_name = str(self.get_parameter("algorithm_module").value)
        self.algorithms = importlib.import_module(algorithm_module_name)

        self.config = yaml.safe_load(Path(self.get_parameter("config_path").value).read_text(encoding="utf-8"))
        self.intrinsics = self.load_intrinsics()
        self.cam_frame = str(self.get_parameter("cam_frame").value)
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

        self.selected = {int(i) for i in self.config["pair_indices"]}
        self.last_index = max(self.selected)
        self.reader = self.read_frames()
        self.tracks = {}
        self.next_track_id = 0
        rate_hz = max(0.5, float(self.get_parameter("rate_hz").value))
        self.timer = self.create_timer(1.0 / rate_hz, self.publish_next)
        


    def reset(self):
        self.reader = self.read_frames()
        self.tracks.clear()
        self.next_track_id = 0

    def next_frame(self):
        try:
            return next(self.reader)
        except StopIteration:
            if not self.loop:
                self.timer.cancel()
                self.get_logger().info("Moving-object scan complete")
                return None
            self.reset()
            return next(self.reader)

    def project(self, depth, stride, mask=None):
        i = self.intrinsics
        return project_depth(depth, i["fx"], i["fy"], i["cx"], i["cy"], i["depth_scale"],
                            stride=stride, mask=mask, max_depth=self.max_depth)

    def build_detection(self, color, depth, mask):
        world, u_pixels, v_pixels = self.project(
            depth, stride=self.mask_stride, mask=mask
            )
        if len(world) < 20:
            return None
        rgb = color[v_pixels, u_pixels, ::-1]
        pixels = color[mask > 0]
        median_bgr = np.median(pixels, axis=0).astype(np.uint8)
        rgba = (*(median_bgr[::-1] / 255.0), 1.0)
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
        color, depth = frame

        raw_mask = self.algorithms.make_colored_mask(color, 150)
        clean_mask = self.algorithms.clean_colored_mask(raw_mask, 5)
        component_masks = self.algorithms.extract_colored_components(clean_mask, self.min_area)
        detections = []
        for mask in component_masks:
            detection = self.build_detection(color, depth, mask)
            if detection is not None:
                detections.append(detection)
        self.update_tracks(detections)

        header = Header(stamp=self.get_clock().now().to_msg(), frame_id=self.cam_frame)
        scene_world, scene_u, scene_v = self.project(
            depth, stride=self.mask_stride, mask=mask
            )
        scene_rgb = color[scene_v, scene_u, ::-1]
        self.scene_cloud_pub.publish(cloud_message(header, scene_world, scene_rgb))

        if detections:
            object_world = np.concatenate([item["world"] for item in detections], axis=0)
            object_rgb = np.concatenate([item["rgb"] for item in detections], axis=0)
        else:
            object_world = np.empty((0, 3), dtype=np.float32)
            object_rgb = np.empty((0, 3), dtype=np.uint8)
        self.mask_cloud_pub.publish(cloud_message(header, object_world, object_rgb))

        tint = color.copy()
        for detection in detections:
            mask = detection["mask"]
            tint[mask > 0] = detection["bgr"]
        overlay = cv2.addWeighted(color, 0.68, tint, 0.32, 0)
        for detection in detections:
            x, y, width, height = cv2.boundingRect(detection["mask"])
            cv2.rectangle(
                overlay, (x, y), (x + width - 1, y + height - 1), CYAN_BGR, 1
            )
            label = f"ID {detection['track_id']}"
            label_y = y - 5 if y >= 16 else y + 13
            cv2.putText(
                overlay, label, (x + 2, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                0.42, (0, 0, 0), 3, cv2.LINE_AA,
            )
            cv2.putText(
                overlay, label, (x + 2, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                0.42, CYAN_BGR, 1, cv2.LINE_AA,
            )
        overlay_msg = self.bridge.cv2_to_imgmsg(overlay, encoding="bgr8")
        overlay_msg.header = Header(stamp=header.stamp, frame_id=self.intrinsics["frame_id"])
        self.overlay_pub.publish(overlay_msg)
        self.marker_pub.publish(self.make_markers(header, detections))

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
            box.color.r, box.color.g, box.color.b, box.color.a = CYAN_RGBA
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


    def load_intrinsics(self):
        topic = self.config["camera_info_topic"]
        info = get_camera_info(self.bag_path, topic=topic)
        return {
            "fx": info.k[0], "fy": info.k[4], "cx": info.k[2], "cy": info.k[5],
            "depth_scale": float(self.config["depth_scale"]),
            "frame_id": info.header.frame_id,
        }

    def read_frames(self):
        pairs = image_pairs(self.bag_path,
                            color_topic=self.config["color_topic"],
                            depth_topic=self.config["depth_topic"])
        for index, (color, depth, _stamp) in enumerate(pairs):
            if index > self.last_index:
                return
            if index in self.selected:
                yield color, depth


def main(args=None):
    rclpy.init(args=args)
    node = MovingObjectVisualizer()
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
