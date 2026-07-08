"""Launch the VLM analyze service + the action-failure monitor.

Any ROS action reaching ABORTED triggers a snapshot of the front camera,
VLM analysis, and a saved incident (frame.jpg + report.json) under
``incidents_dir``.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    image_topic = LaunchConfiguration("image_topic")
    vlm_url = LaunchConfiguration("vlm_url")
    model = LaunchConfiguration("model")
    incidents_dir = LaunchConfiguration("incidents_dir")
    trigger_on_canceled = LaunchConfiguration("trigger_on_canceled")

    return LaunchDescription(
        [
            DeclareLaunchArgument("image_topic", default_value="/camera/image_raw"),
            DeclareLaunchArgument("vlm_url", default_value="http://localhost:11434/api/chat"),
            DeclareLaunchArgument("model", default_value="qwen3-vl:8b-instruct"),
            DeclareLaunchArgument("incidents_dir", default_value="/vlm_incidents"),
            DeclareLaunchArgument("trigger_on_canceled", default_value="false"),
            Node(
                package="amiga_vlm_bridge",
                executable="vlm_analyze_server",
                name="vlm_analyze_server",
                output="screen",
                parameters=[
                    {
                        "image_topic": image_topic,
                        "vlm_url": vlm_url,
                        "model": model,
                        "incidents_dir": incidents_dir,
                    }
                ],
            ),
            Node(
                package="amiga_vlm_bridge",
                executable="action_fail_monitor",
                name="action_fail_monitor",
                output="screen",
                parameters=[{"trigger_on_canceled": trigger_on_canceled}],
            ),
        ]
    )
