import os
from glob import glob
from setuptools import setup

package_name = "factory_bot"


def model_data():
    """Install meshes, material definitions and textures with their relative paths."""
    return [("share/" + package_name + "/" + folder,
             [os.path.join(folder, name) for name in names])
            for folder, _, names in os.walk("models") if names]


def files(pattern):
    """All files (not folders) matching a pattern, e.g. 'config/*.yaml'."""
    return [f for f in glob(pattern) if os.path.isfile(f)]


setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", files("launch/*.py")),
        ("share/" + package_name + "/config", files("config/*.yaml") + files("config/*.zip") + files("config/*.npz")),
        ("share/" + package_name + "/config/scenarios", files("config/scenarios/*.yaml")),
        ("share/" + package_name + "/urdf", files("urdf/*")),
        ("share/" + package_name + "/worlds", files("worlds/*")),
        ("share/" + package_name + "/maps", files("maps/*")),
        ("share/" + package_name + "/rviz", files("rviz/*")),
    ] + model_data(),
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ros",
    maintainer_email="ros@todo.todo",
    description="Two-robot factory material delivery fleet",
    license="MIT",
    entry_points={
        "console_scripts": [
            "obstacle_mover = factory_bot.obstacle_mover:main",
            "cargo_manager = factory_bot.cargo_manager:main",
            "mapping_driver = factory_bot.mapping_driver:main",
            "map_viewer = factory_bot.map_viewer:main",
            "ogm_mapper = factory_bot.ogm_mapper:main",
            "mapping_check = factory_bot.mapping_check:main",
            "compare_maps = factory_bot.compare_maps:main",
            "benchmark_mapping = factory_bot.benchmark_mapping:main",
            "odom_test = factory_bot.odom_test:main",
            "icp_localizer = factory_bot.icp_localizer:main",
            "loc_check = factory_bot.loc_check:main",
            "show_grid = factory_bot.show_grid:main",
            "plan_benchmark = factory_bot.plan_benchmark:main",
            "track_benchmark = factory_bot.track_benchmark:main",
            "navigator = factory_bot.navigator:main",
            "train_navigation = factory_bot.train_navigation:main",
            "benchmark_navigation = factory_bot.benchmark_navigation:main",
            "nav_test = factory_bot.nav_test:main",
            "fleet_trial = factory_bot.fleet_trial:main",
            "compare = factory_bot.compare:main",
            "fleet_manager = factory_bot.fleet_manager:main",
            "peer = factory_bot.peer:main",
            "send_job = factory_bot.send_job:main",
            "call_emergency = factory_bot.call_emergency:main",
            "traffic_manager = factory_bot.traffic_manager:main",
            "traffic_test = factory_bot.traffic_test:main",
            "dashboard = factory_bot.dashboard:main",
            "map_coordinator = factory_bot.map_coordinator:main",
            "mapping_engine = factory_bot.mapping_engine:main",
        ],
    },
)
