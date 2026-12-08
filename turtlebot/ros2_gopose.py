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
Goes to a specific pose or point given as a cli argument.
Depends on number of arguments given.
'''


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))

class GoGoal(Node):

    def __init__(self, goal_x, goal_y, goal_theta):
        super().__init__('Go2Goal')
        self.publisher_ = self.create_publisher(Twist, '/cmd_vel', 10)
        self.subscriber = self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        self.publisher2_ = self.create_publisher(Float64, '/errors/distance', 10)
        self.publisher3_ = self.create_publisher(Float64, '/errors/heading', 10)
        self.create_timer(0.1, self.controller)

        self.goal_x = goal_x
        self.goal_y = goal_y
        self.goal_theta = goal_theta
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
        dx, dy = self.goal_x - x, self.goal_y - y
        dist = math.hypot(dx, dy)
        self.publisher2_.publish(Float64(data=dist)) # Publish distance error to topic.

        cmd = Twist()
        if dist > 0.05:
            heading_e = wrap(math.atan2(dy, dx) - yaw)
            cmd.angular.z = max(-1.0, min(1.0, 0.6 * heading_e))
            if abs(heading_e) < 0.2:
                cmd.linear.x = min((0.4 * dist), 0.2)

        else:
            if self.goal_theta == None:
                self.done = True
                self.get_logger().info('Goal point reached.')
                return
            theta_e = wrap(self.goal_theta - yaw)
            self.publisher3_.publish(Float64(data=theta_e)) # Publish goal heading error to topic.
            if abs(theta_e) < 0.05:
                self.done = True
                self.get_logger().info('Goal pose reached.')
                return
            cmd.angular.z = max(-1.0, min(1.0, 0.6 * theta_e))

        self.publisher_.publish(cmd)
    
def main(args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)

 
    argv = sys.argv[1:]
    try:
        values = [float(v) for v in argv]
    except ValueError:
        print('Invalid usage')
        rclpy.try_shutdown()
        return 1

    if len(values) == 2:
        goal_x, goal_y = values
        goal_theta = None
    elif len(values) == 3:
        goal_x, goal_y, goal_theta = values
    else:
        print('Invalid usage')
        rclpy.try_shutdown()
        return 1
    
    node = GoGoal(goal_x, goal_y, goal_theta)
    node.get_logger().info('Goal received.')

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
