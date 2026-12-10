"""Offline checks of actual launch wiring and map loading; never start ROS nodes."""
import importlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, TimerAction
from launch.utilities import normalize_to_list_of_substitutions, perform_substitutions
from launch_ros.actions import Node as LaunchNode
from launch_ros.utilities import evaluate_parameters

from factory_bot.map_source import resolve_map_yaml
from factory_bot.map_catalog import navigation_command

PKG = Path(__file__).resolve().parents[1]
MAP_COMPONENTS = {'map_server', 'icp_localizer', 'navigator', 'fleet_manager', 'traffic_manager'}


@pytest.fixture
def selected_map(tmp_path):
    folder = tmp_path / 'selected map'
    folder.mkdir()
    pixels = np.full((32, 32), 254, dtype=np.uint8)
    pixels[2, 3] = 0
    (folder / 'scan.pgm').write_bytes(b'P5\n32 32\n255\n' + pixels[::-1].tobytes())
    path = folder / 'factory_map.yaml'
    path.write_text(yaml.safe_dump({'image': 'scan.pgm', 'resolution': .05,
        'origin': [-1.3, -1.3, 0.], 'negate': 0, 'occupied_thresh': .65, 'free_thresh': .196}))
    return path


def text(value, context):
    return perform_substitutions(context, normalize_to_list_of_substitutions(value))


def launch_nodes(filename, overrides=None):
    """Expand our real includes/functions as descriptions only, skipping Gazebo/RViz execution."""
    context = LaunchContext()
    context.launch_configurations.update(overrides or {})
    path = PKG / 'launch' / filename
    spec = importlib.util.spec_from_file_location('map_test_' + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Load includes from this source package (also works before installation).
    module.get_package_share_directory = lambda name: str(PKG)
    description = module.generate_launch_description()
    result = []

    def visit(actions):
        for action in actions:
            if isinstance(action, DeclareLaunchArgument):
                if action.name not in context.launch_configurations:
                    context.launch_configurations[action.name] = text(action.default_value, context)
            elif isinstance(action, OpaqueFunction):
                visit(action.execute(context) or [])
            elif isinstance(action, TimerAction):
                visit(action.actions)
            elif isinstance(action, IncludeLaunchDescription):
                # This loads a description, never executes its actions. The public
                # location property becomes a resolved filename after this call.
                action.launch_description_source.get_launch_description(context)
                child = Path(action.launch_description_source.location).name
                if child not in {'fleet.launch.py', 'navigation.launch.py', 'localization.launch.py', 'navigation_group.launch.py'}:
                    continue
                args = dict(context.launch_configurations)
                args.update({text(k, context): text(v, context) for k, v in action.launch_arguments})
                result.extend(launch_nodes(child, args))
            elif isinstance(action, LaunchNode):
                executable = text(action.node_executable, context)
                if executable in MAP_COMPONENTS or executable == 'map_coordinator':
                    # Inspect the normalized parameter dictionaries without executing Node actions.
                    params = {}
                    for item in evaluate_parameters(context, action._Node__parameters):
                        params.update(item)
                    if executable == 'map_coordinator':
                        command = navigation_command(params['map_yaml'], params['robots'], params['algorithm'],
                                                     params['controller'], params['traffic'])
                        args = dict(context.launch_configurations)
                        args.update(dict(item.split(':=', 1) for item in command[4:]))
                        result.extend(launch_nodes(command[3], args))
                    else:
                        result.append((executable, params))

    visit(description.entities)
    return result


@pytest.mark.parametrize('entry,count', [('demo.launch.py', 9), ('fleet.launch.py', 9),
                                        ('navigation.launch.py', 7), ('localization.launch.py', 4),
                                        ('navigation_group.launch.py', 8)])
@pytest.mark.parametrize('robots', ['robot1,robot2', 'robot1,robot2,robot3'])
def test_selected_map_reaches_every_consumer_in_each_entry_point(selected_map, entry, count, robots):
    nodes = launch_nodes(entry, {'map': str(selected_map), 'algorithm': 'bfs', 'controller': 'pid',
                                'allocation': 'optimal', **({'robots':robots} if robots=='robot1,robot2' else {})})
    names=robots.split(',')
    assert len(nodes) == count-(1 if entry=='localization.launch.py' else 2)*(3-len(names))
    for executable, params in nodes:
        key = 'yaml_filename' if executable == 'map_server' else 'map_yaml'
        assert params[key] == str(selected_map.resolve())
        if executable == 'navigator':
            assert params['algorithm'] == 'bfs' and params['controller'] == 'pid'
        elif executable == 'icp_localizer':
            assert params['initial_pose'] == pytest.approx([1.6*names.index(params['robot']),0.,0.])
        elif executable == 'fleet_manager':
            assert params['algorithm'] == 'bfs' and params['allocation'] == 'optimal'
    if entry in ('demo.launch.py', 'fleet.launch.py'):
        assert {p['robot'] for e, p in nodes if e == 'navigator'} == set(names)
        assert all(list(p['robots'])==names for e,p in nodes if e in ('fleet_manager','traffic_manager'))
        assert {e for e, p in nodes} == MAP_COMPONENTS


def test_default_map_and_traffic_disabled_remain_compatible():
    nodes = launch_nodes('demo.launch.py', {'traffic': 'false'})
    expected = str((PKG / 'maps/factory_map.yaml').resolve())
    assert len(nodes) == 8
    assert not any(e == 'traffic_manager' for e, p in nodes)
    assert all(p.get('map_yaml', p.get('yaml_filename')) == expected for e, p in nodes)


def test_restart_group_preserves_actual_robot_poses_and_individual_navigation_defaults(selected_map):
    import json
    poses = {'robot1': [3, 4, .2], 'robot2': [8, 6, 1.]}
    profiles = {'robot1': {'algorithm': 'bfs', 'controller': 'pid'},
                'robot2': {'algorithm': 'dijkstra', 'controller': 'pure_pursuit'}}
    # Two-robot override must keep the previous wiring (map, 2 ICP, 2 nav, traffic).
    nodes = launch_nodes('navigation_group.launch.py', {'map': str(selected_map), 'robots': 'robot1,robot2',
        'initial_poses': json.dumps(poses), 'profiles': json.dumps(profiles)})
    assert len(nodes) == 6  # map server, two ICPs, two navigators, traffic; fleet remains outside
    for executable, params in nodes:
        if executable == 'icp_localizer':
            assert tuple(params['initial_pose']) == tuple(poses[params['robot']])
        elif executable == 'navigator':
            assert params['algorithm'] == profiles[params['robot']]['algorithm']
            assert params['controller'] == profiles[params['robot']]['controller']


def test_launch_expands_one_selection_consistently_and_never_silently_falls_back(selected_map, monkeypatch):
    monkeypatch.setenv('SELECTED_FACTORY_MAP', str(selected_map))
    nodes = launch_nodes('fleet.launch.py', {'map': '$SELECTED_FACTORY_MAP'})
    assert all(p.get('map_yaml', p.get('yaml_filename')) == str(selected_map) for e, p in nodes)
    with pytest.raises(FileNotFoundError, match='Selected map YAML'):
        launch_nodes('fleet.launch.py', {'map': str(selected_map.parent / 'missing.yaml')})


def test_map_path_supports_home_relative_paths_and_symlinks(selected_map, tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.chdir(tmp_path)
    alias = tmp_path / 'alias.yaml'
    alias.symlink_to(selected_map)
    assert resolve_map_yaml('~/alias.yaml') == str(selected_map)
    assert resolve_map_yaml('alias.yaml') == str(selected_map)
    with pytest.raises(ValueError, match='empty'):
        resolve_map_yaml('   ')
    with pytest.raises(FileNotFoundError):
        resolve_map_yaml(tmp_path)


@pytest.mark.parametrize('module_name,class_name', [('fleet_manager', 'FleetManager'),
    ('traffic_manager', 'TrafficManager'), ('navigator', 'Navigator'), ('icp_localizer', 'IcpLocalizer')])
def test_real_constructors_read_the_selected_grid_not_the_generated_map(selected_map, monkeypatch,
                                                                       module_name, class_name):
    """Intercept at map loading, before any subscription, publisher or timer is created."""
    from rclpy.node import Node
    from factory_bot.planning_grid import PlanningGrid
    module = importlib.import_module('factory_bot.' + module_name)
    monkeypatch.setenv('SELECTED_FACTORY_MAP', str(selected_map))
    overrides = {'map_yaml': '$SELECTED_FACTORY_MAP'}
    values = {}
    monkeypatch.setattr(Node, '__init__', lambda self, *a, **kw: None)
    def declare(self, name, default):
        values[name] = overrides.get(name, default)
        return SimpleNamespace(value=values[name])
    monkeypatch.setattr(Node, 'declare_parameter', declare)
    monkeypatch.setattr(Node, 'get_parameter', lambda self, name: SimpleNamespace(value=values[name]))
    loaded = []
    class MapLoaded(Exception):
        pass
    if module_name == 'icp_localizer':
        original = module.load_map
        def load(path):
            occupied, res, origin = original(path)
            loaded.append((path, occupied))
            raise MapLoaded
        monkeypatch.setattr(module, 'load_map', load)
    else:
        original = PlanningGrid.from_files
        def load(path, *args):
            grid = original(path, *args)
            loaded.append((path, grid.occupied))
            raise MapLoaded
        monkeypatch.setattr(PlanningGrid, 'from_files', staticmethod(load))
    with pytest.raises(MapLoaded):
        getattr(module, class_name)()
    path, occupied = loaded[0]
    assert path == str(selected_map)
    assert occupied.shape == (32, 32) and occupied.sum() == 1 and occupied[2, 3]


def setup_module_launch(filename, robots, monkeypatch):
    spec=importlib.util.spec_from_file_location('fleet_wiring_'+filename, PKG/'launch'/filename)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    monkeypatch.setattr(module,'get_package_share_directory',lambda name:str(PKG))
    context=LaunchContext();context.launch_configurations['robots']=robots
    for action in module.generate_launch_description().entities:
        if isinstance(action,DeclareLaunchArgument) and action.name not in context.launch_configurations:
            context.launch_configurations[action.name]=text(action.default_value,context)
    return module,context


@pytest.mark.parametrize('robots,delay', [('robot1,robot2',15.),('robot1,robot2,robot3',21.)])
def test_demo_waits_for_last_controllers_and_configures_dashboard(robots,delay,monkeypatch):
    module,context=setup_module_launch('demo.launch.py',robots,monkeypatch)
    monkeypatch.setattr(module,'TimerAction',lambda **kw:SimpleNamespace(**kw))
    monkeypatch.setattr(module,'Node',lambda **kw:SimpleNamespace(**kw))
    actions=module.launch_setup(context)
    assert actions[-1].period==delay
    assert [text(a,context) for a in actions[1].arguments]==['--robots',robots]


@pytest.mark.parametrize('robots', ['robot1,robot2','robot1,robot2,robot3'])
def test_sim_spawn_controllers_and_sensor_bridges_follow_selected_fleet(robots,monkeypatch):
    module,context=setup_module_launch('fleet_sim.launch.py',robots,monkeypatch)
    for name in ['Node','TimerAction','OnProcessExit']:
        monkeypatch.setattr(module,name,lambda **kw:SimpleNamespace(**kw))
    monkeypatch.setattr(module,'RegisterEventHandler',lambda handler:handler)
    actions=module.launch_setup(context);names=robots.split(',')
    timers=[a for a in actions if isinstance(a,SimpleNamespace) and hasattr(a,'period')]
    assert [a.period for a in timers]==[2.+6.*i for i in range(len(names))]
    for index,(name,timer) in enumerate(zip(names,timers)):
        rsp,spawn,on_spawn,on_jsb=timer.actions
        assert rsp.namespace==name
        assert spawn.arguments[:4]==['-topic','/'+name+'/robot_description','-name',name]
        assert float(spawn.arguments[5])==pytest.approx(1.+1.6*index)
        assert float(spawn.arguments[7])==1.
        assert on_spawn.target_action is spawn
        jsb=on_spawn.on_exit[0];diff=on_jsb.on_exit[0]
        assert on_jsb.target_action is jsb
        assert jsb.arguments[:3]==['joint_state_broadcaster','-c','/'+name+'/controller_manager']
        assert diff.arguments[:3]==['diff_drive_controller','-c','/'+name+'/controller_manager']
        assert f'-r /{name}/diff_drive_controller/cmd_vel:=/{name}/cmd_vel' in diff.arguments[-1]
    bridge=next(a for a in actions if getattr(a,'executable',None)=='parameter_bridge' and not hasattr(a,'name'))
    assert {a.split('/')[1] for a in bridge.arguments if a.startswith('/robot')}==set(names)
    for executable in ('obstacle_mover','cargo_manager'):
        node=next(a for a in actions if getattr(a,'executable',None)==executable)
        assert node.parameters[0]['robots']==names


@pytest.mark.parametrize('robots', [('robot1','robot2'),('robot1','robot2','robot3')])
def test_survey_checks_yaml_homes_and_holds_every_peer(robots):
    from factory_bot.mapping_controls import MappingControls
    stations=yaml.safe_load((PKG/'config/stations.yaml').read_text())['stations']
    values={'/fleet/obstacles_state':{'enabled':False,'settled':True,'places':{'pallet_1':'parked'}}}
    for index,r in enumerate(robots):
        home=stations[f'HOME_{index+1}']
        values['/'+r+'/nav_status']={'pose':[home['x'],home['y'],home['yaw']],'survey_hold':r!='robot1'}
    owner=SimpleNamespace(share=PKG,robots=robots,machine=SimpleNamespace(phase='READY'),preparing=None,
                          check_idle=lambda:None,value=lambda topic:values.get(topic,{}))
    io=SimpleNamespace(owner=owner)
    MappingControls.check_start(io)
    assert MappingControls.parked(io)
    peer=values['/'+robots[-1]+'/nav_status'];peer['survey_hold']=False
    assert not MappingControls.parked(io)
    peer['survey_hold']=True;peer['pose'][0]+=.4
    with pytest.raises(ValueError,match='home stations'):MappingControls.check_start(io)


@pytest.mark.parametrize('poses,expected', [([(0.,0.),(3.,0.)],3.),
    ([(0.,0.),(3.,0.),(3.,.5)],.5), ([(0.,0.),None,(0.,2.)],2.), ([(0.,0.),None],None)])
def test_traffic_separation_is_minimum_of_all_available_pairs(poses,expected):
    from factory_bot.traffic_manager import TrafficManager
    from factory_bot.traffic import RobotView
    views={f'robot{i+1}':RobotView(f'robot{i+1}',(*p,0.) if p else None,False,[]) for i,p in enumerate(poses)}
    command=lambda:{'cmd':'go','because':None,'rule':None,'spot':None}
    rules=SimpleNamespace(cmd={n:command() for n in views},update=lambda *_:{n:command() for n in views})
    owner=SimpleNamespace(now=lambda:1.,robots=list(views),view=lambda n,now:views[n],rules=rules,closest_m=float('inf'),
        pub={n:SimpleNamespace(publish=lambda msg:None) for n in views},sent={},last_send={})
    TrafficManager.tick(owner)
    assert owner.closest_m==(expected if expected is not None else float('inf'))


def test_parking_home_is_valid_for_navigation_but_rejected_for_delivery_and_emergency():
    import json
    from factory_bot.fleet_manager import FleetManager
    stations=yaml.safe_load((PKG/'config/stations.yaml').read_text())['stations'];errors=[]
    owner=SimpleNamespace(stations=stations,counter=0,jobs=[],now=lambda:0.,get=lambda k:'TOOL_CRIB',
        allocate=lambda now:None,get_logger=lambda:SimpleNamespace(error=errors.append,info=lambda msg:None,warn=lambda msg:None))
    for pickup,dropoff in [('STORES','HOME_3'),('HOME_3','STORES')]:
        FleetManager.on_request(owner,SimpleNamespace(data=json.dumps({'pickup':pickup,'dropoff':dropoff})))
    FleetManager.on_emergency(owner,SimpleNamespace(data=json.dumps({'station':'HOME_3'})))
    assert len(errors)==3 and all('Parking-only' in e for e in errors) and not owner.jobs
    FleetManager.on_request(owner,SimpleNamespace(data=json.dumps({'pickup':'HOME_1','dropoff':'STORES'})))
    assert len(owner.jobs)==1  # Existing homes still accept their original cargo jobs.


def test_sparse_fleet_home_follows_robot_name_not_list_position(selected_map, monkeypatch):
    """robots:=robot1,robot3 must park on HOME_3, not HOME_2 from list index."""
    from rclpy.node import Node
    from factory_bot.fleet_manager import FleetManager
    monkeypatch.setattr('factory_bot.fleet_manager.get_package_share_directory', lambda name: str(PKG))
    overrides = {'robots': ['robot1', 'robot3'], 'map_yaml': str(selected_map)}
    values = {}
    monkeypatch.setattr(Node, '__init__', lambda self, *a, **kw: None)
    def declare(self, name, default):
        values[name] = overrides.get(name, default)
        return SimpleNamespace(value=values[name])
    monkeypatch.setattr(Node, 'declare_parameter', declare)
    monkeypatch.setattr(Node, 'get_parameter', lambda self, name: SimpleNamespace(value=values[name]))
    monkeypatch.setattr(Node, 'create_subscription', lambda *a, **k: None)
    monkeypatch.setattr(Node, 'create_publisher', lambda *a, **k: None)
    monkeypatch.setattr(Node, 'create_service', lambda *a, **k: None)
    monkeypatch.setattr(Node, 'create_timer', lambda *a, **k: None)
    monkeypatch.setattr(Node, 'get_logger', lambda self: SimpleNamespace(info=lambda *a, **k: None))
    fleet = FleetManager()
    assert fleet.robots['robot1']['home'] == 'HOME_1'
    assert fleet.robots['robot3']['home'] == 'HOME_3'


def test_robot3_reuses_mesh_with_green_material_through_urdf_to_sdf(tmp_path):
    import subprocess
    import xml.etree.ElementTree as ET
    import xacro
    document=xacro.process_file(str(PKG/'urdf/fleet_bot.urdf.xacro'),mappings={'ns':'robot3'}).toxml()
    robot=ET.fromstring(document);visual=robot.find("link[@name='base_link']/visual")
    assert visual.find('geometry/mesh').get('filename').endswith('/body_amber.obj')
    assert visual.find('material/color').get('rgba')=='0.22 0.65 0.32 1'
    urdf=tmp_path/'robot3.urdf';urdf.write_text(document)
    result=subprocess.run(['gz','sdf','-p',str(urdf)],capture_output=True,text=True,check=True)
    sdf=ET.fromstring(result.stdout)
    shell=next(v for v in sdf.findall('.//visual')
               if v.find('geometry/mesh/uri') is not None and v.find('geometry/mesh/uri').text.endswith('/body_amber.obj'))
    diffuse=[float(x) for x in shell.find('material/diffuse').text.split()]
    # SDFormat brightens the URDF diffuse colour; the green hue must survive conversion.
    assert [x/max(diffuse[:3]) for x in diffuse[:3]]==pytest.approx([.22/.65,1.,.32/.65])
    assert diffuse[3]==1.
