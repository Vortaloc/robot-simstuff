## Install
Merge folders with detect-and-track root.

Add "scan_object_visualizer2 = exercise4_perception.scan_rviz_node2:main" to entry_points in setup.py


Add moving object tracking rosbag path to EXERCISE4_BAG_PATH2 to activate_workspace.sh

Run moving object tracking with:
ros2 launch exercise4_perception object_moving.launch.py   "bag_path:=${EXERCISE4_BAG_PATH2}"   algorithm_module:=workspace.scan_algorithms


# License
Files originally from KulunuOS. Source: https://github.com/KulunuOS/detect-and-track under Apache Liense 2.0.