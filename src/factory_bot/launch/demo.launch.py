"""Start the complete factory fleet, with an optional RViz window."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def launch_setup(context, *args, **kwargs):
    share = get_package_share_directory("factory_bot")

    def include(name, arguments):
        return IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(share, "launch", name)),
            launch_arguments=arguments.items())

    robots = [r.strip() for r in LaunchConfiguration("robots").perform(context).split(",") if r.strip()]
    # Spawns at 2 + 6*i s; wait ~7 s after the last spawn for controllers.
    fleet_delay = 2.0 + 6.0 * max(len(robots) - 1, 0) + 7.0
    return [
        include("fleet_sim.launch.py", {
            name: LaunchConfiguration(name) for name in (
                "gui", "movers", "mover_patience", "robots", "cameras",
                "camera_width", "camera_height", "camera_rate")}),
        Node(package="factory_bot", executable="dashboard", output="screen",
             arguments=["--robots", LaunchConfiguration("robots")],
             parameters=[{"use_sim_time": True}],
             condition=IfCondition(LaunchConfiguration("dashboard"))),
        TimerAction(period=fleet_delay, actions=[
            include("fleet.launch.py", {
                "managed_maps": "true",
                **{
                name: LaunchConfiguration(name)
                for name in ("robots", "map", "controller", "algorithm", "icp_backend",
                             "allocation", "traffic", "coordination")}}),
            Node(package="rviz2", executable="rviz2", output="screen",
                 arguments=["-d", os.path.join(share, "rviz", "navigation.rviz")],
                 parameters=[{"use_sim_time": True}],
                 condition=IfCondition(LaunchConfiguration("rviz"))),
        ]),
    ]


def generate_launch_description():
    share = get_package_share_directory("factory_bot")
    return LaunchDescription([
        DeclareLaunchArgument("gui", default_value="true"),
        DeclareLaunchArgument("rviz", default_value="false"),
        DeclareLaunchArgument("movers", default_value="true"),
        DeclareLaunchArgument("mover_patience", default_value="0.0"),
        DeclareLaunchArgument("robots", default_value="robot1,robot2,robot3"),
        DeclareLaunchArgument("map", default_value=os.path.join(share, "maps", "factory_map.yaml"),
                              description="Saved map YAML shared by all navigation components"),
        DeclareLaunchArgument("controller", default_value="pure_pursuit"),
        DeclareLaunchArgument("algorithm", default_value="astar"),
        DeclareLaunchArgument("icp_backend", default_value="python"),
        DeclareLaunchArgument("allocation", default_value="greedy"),
        DeclareLaunchArgument("traffic", default_value="true"),
        DeclareLaunchArgument("coordination", default_value="central"),
        DeclareLaunchArgument("dashboard", default_value="true"),
        DeclareLaunchArgument("cameras", default_value="true"),
        DeclareLaunchArgument("camera_width", default_value="512"),
        DeclareLaunchArgument("camera_height", default_value="288"),
        DeclareLaunchArgument("camera_rate", default_value="8.0"),
        OpaqueFunction(function=launch_setup),
    ])
