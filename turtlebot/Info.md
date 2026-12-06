## Turtlesim

Command for moving in a circle:
ros2 topic pub /turtle1/cmd_vel geometry_msgs/msg/Twist "{linear: {x: -0.5, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.5}}"

Commands for moving a square pattern:
ros2 topic pub --once /turtle1/cmd_vel geometry_msgs/msg/Twist "{linear: {x: 2.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}" && \
ros2 topic pub --once /turtle1/cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.0, y: 2.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}" && \
ros2 topic pub --once /turtle1/cmd_vel geometry_msgs/msg/Twist "{linear: {x: -2.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}" && \
ros2 topic pub --once /turtle1/cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.0, y: -2.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}"

## Turtlebot control

Define robot:
export TURTLEBOT3_MODEL=waffle_pi

Launch simulation: 
ros2 launch turtlebot3_gazebo turtlebot3_world.launch.py

Go to point (x, y) from robot's current location:
python3 ros2_gopoint.py [x] [y]

Go to world pose (x, y, theta):
python3 ros2_gopose.py [x] [y] [theta]

Follow a path ((x1, y1), (x2, y2), ... , (x1, y1)):
Square:
python3 ros2_gopath.py -1.5 -1.5 1.5 -1.5 1.5 1.5 -1.5 1.5 -1.5 -1.5

Snake:
python3 ros2_gopath.py -1.5 -1.5 -0.5 -1.5 -0.5 1.5 0.5 1.5 0.5 -1.5 1.5 -1.5 1.5 -0.5 -1.5 -0.5 -1.5 0.5 1.5 0.5 1.5 1.5 -1.5 1.5 -1.5 -1.5

Empty world for more complex shapes:
ros2 launch turtlebot3_gazebo empty_world.launch.py

Follow a path defined by shape (ellipse, sine):
Sine wave:
python3 ros2_goshape.py sine

Ellipse:
python3 ros2_goshape.py ellipse



## Controller evaluation

Two rosbags:
Topics /odom /cmd_vel /clock /errors/distance recorded in rosbag sine_path when robot set to follow a sine wave path.
Topics /odom /cmd_vel /clock /errors/distance /errors/heading recorded in rosbag move_to_pose when robot set to 4 different poses.

Visualizing robot's position:
ros2 run rqt_plot rqt_plot /odom/pose/pose/position/y

Visualizing velocity comamnds:
ros2 run rqt_plot rqt_plot /cmd_vel/linear/x /cmd_vel/angular/z

Visualizing robot's velocities:
ros2 run rqt_plot rqt_plot /odom/twist/twist/linear/x /odom/twist/twist/angular/z

Visualizing distance error:
ros2 run rqt_plot rqt_plot /errors/distance/data /errors/heading/data

Plots are saved from visualizations to plots folder, errors.svg are from move_to_pose while others are from sine_path rosbag.