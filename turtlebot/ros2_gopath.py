import rclpy
import sys
import math

from rclpy.signals import SignalHandlerOptions
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64

'''
Simple P (proportional) controller.
Follows a path given as a cli argument.
'''


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))

class GoGoal(Node):

    def __init__(self, path):
        super().__init__('Go2Goal')
        self.publisher_ = self.create_publisher(Twist, '/cmd_vel', 10)
        self.subscriber = self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        self.publisher2_ = self.create_publisher(Float64, '/errors/distance', 10)
        self.create_timer(0.1, self.controller)

        self.path = path
        self.idx = 0
        self.last_idx = len(path) - 1
        self.pose = None
        self.done = False

    def odom_callback(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                         1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.pose = (p.x, p.y, yaw)
        
    def stop_turtlebot(self):
        self.get_logger().info('Stopping turtlebot.')
        self.publisher_.publish(Twist())


    def controller(self):
        if self.done or self.pose is None:
            return
        
        x, y, yaw = self.pose
        goal_x, goal_y = self.path[self.idx]
        dx, dy = goal_x - x, goal_y - y
        dist = math.hypot(dx, dy)
        self.publisher2_.publish(Float64(data=dist)) # Publish distance error to topic.

        if dist < 0.05:
            if self.idx == self.last_idx:
                self.done = True
                self.get_logger().info('Path complete.')
                return
            self.idx += 1
            self.get_logger().info(f'Point #{self.idx} reached.')
        
        heading_e = wrap(math.atan2(dy, dx) - yaw)
        cmd = Twist()
        cmd.angular.z = max(-1.0, min(1.0, 0.6 * heading_e))
        if abs(heading_e) < 0.2:
            cmd.linear.x = min((0.4 * dist), 0.2)


        self.publisher_.publish(cmd)
    
def main(args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)

 
    argv = sys.argv[1:]
    try:
        values = [float(v) for v in argv]
    except len(values) < 2 or len(values) % 2:
        print('Invalid usage')
        rclpy.try_shutdown()
        return 1
    path = list(zip(values[0::2], values[1::2]))
    node = GoGoal(path)
    node.get_logger().info('Goal path received.')

    try:
        while not node.done:
            rclpy.spin_once(node)
    	
    except KeyboardInterrupt:
        node.get_logger().info('Interrupted, shutting down.')

    finally:
        node.stop_turtlebot()
        node.destroy_node()
        rclpy.try_shutdown()

    	
if __name__ == '__main__':
    main()
