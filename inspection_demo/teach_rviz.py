"""One session-scoped RViz client for the post-lift teaching worker."""

from contextlib import contextmanager, suppress
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile


def _check_namespace(namespace):
    if not isinstance(namespace, str) or not re.fullmatch(r'/nero_teach_[0-9a-f]{32}', namespace):
        raise ValueError('RViz 위치 기록 세션 이름 오류')


def _ros_args(namespace):
    """Share observations with MoveIt while sending goals and Stop to this session."""
    _check_namespace(namespace)
    args = ['--ros-args', '-r', '__ns:='+namespace]
    for name in ('joint_states', 'tf', 'tf_static', 'monitored_planning_scene',
                 'display_planned_path', 'get_planning_scene', 'query_planner_interface',
                 'query_planner_interfaces', 'get_planner_params', 'compute_ik', 'compute_fk',
                 'compute_cartesian_path', 'check_state_validity', 'plan_kinematic_path'):
        args.extend(('-r', f'{namespace}/{name}:=/{name}'))
    # Humble rcl_action creates five entities from the original action name.
    # A remap of just the base name leaves absolute send_goal clients global.
    # __ns handles relative names. Cover absolute fallbacks individually too.
    for name in ('move_action', 'execute_trajectory'):
        for suffix in ('', '/_action/send_goal', '/_action/get_result',
                       '/_action/cancel_goal', '/_action/feedback', '/_action/status'):
            args.extend(('-r', f'/{name}{suffix}:={namespace}/{name}{suffix}'))
    for name in ('trajectory_execution_event', 'planning_scene', 'planning_scene_world',
                 'collision_object', 'attached_collision_object', 'apply_planning_scene',
                 'clear_octomap', 'set_planner_params'):
        args.extend(('-r', f'/{name}:={namespace}/{name}'))
    return args


def _arguments(cfg, namespace, stage):
    # Load MoveIt, render the URDF and copy its meshes only in the child.
    from xml.etree import ElementTree as ET
    import yaml
    from field_runtime import BASE, VENDOR, model
    from start_moveit import configuration

    args = _ros_args(namespace)
    robot, semantic = model(cfg, stage, pickup_tips=True)
    description = ET.tostring(robot, encoding='unicode')
    params = configuration(description, semantic, use_sim_time=False)
    # Only RViz parameters. No controller manager or second planning server.
    inputs = {key: params[key] for key in ('use_sim_time', 'robot_description_kinematics',
                                          'robot_description_planning', 'default_planning_pipeline',
                                          'planning_pipelines', 'ompl')}
    inputs.update(robot_description=description, robot_description_semantic=semantic)
    parameters = stage / 'rviz.yaml'
    parameters.write_text(yaml.safe_dump({'/**': {'ros__parameters': inputs}}))

    view = yaml.safe_load((VENDOR.parent / 'agx_arm_moveit/config/moveit.rviz').read_text())
    manager = view['Visualization Manager']
    manager['Global Options']['Fixed Frame'] = BASE
    manager['Views']['Current'].update({'Target Frame': BASE, 'Distance': 2.25,
                                       'Pitch': .64, 'Yaw': -1.94,
                                       'Focal Point': {'X': .30, 'Y': -.12, 'Z': .23}})
    planning, = (item for item in manager['Displays']
                 if item['Class'] == 'moveit_rviz_plugin/MotionPlanning')
    planning['Move Group Namespace'] = namespace
    planning['Planning Scene Topic'] = '/monitored_planning_scene'
    planning['Planning Request'].update({'Planning Group': 'arm', 'Query Start State': False,
                                         'Query Goal State': True})
    planning['Planned Path'].update({'Trajectory Topic': '/display_planned_path',
                                     'Loop Animation': False})
    planning['Scene Robot'].update({'Show Robot Visual': True, 'Robot Alpha': 1.0})
    planning['Scene Geometry'].update({'Show Scene Geometry': True, 'Scene Alpha': .55})
    view['Window Geometry'].update({'Width': 1360, 'Height': 820})
    layout = stage / 'teach.rviz'
    layout.write_text(yaml.safe_dump(view, sort_keys=False))
    return ['rviz2', '-d', str(layout), *args, '--params-file', str(parameters)]


@contextmanager
def launch_rviz(cfg, namespace):
    """Return immediately. The Python child execs RViz, retaining its PID and group."""
    _check_namespace(namespace)
    if os.environ.get('NERO_CONSOLE') != '1' or not os.environ.get('DISPLAY'):
        raise RuntimeError('실물 통합창의 RViz 표시 연결을 확인하세요.')
    with tempfile.TemporaryDirectory(prefix='nero-teach-', dir='/tmp') as folder:
        stage = Path(folder)
        (stage/'setup.json').write_text(json.dumps(cfg, allow_nan=False))
        env = dict(os.environ, HOME=folder, ROS_LOG_DIR=str(stage/'ros-log'),
                   OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                   LIBGL_ALWAYS_SOFTWARE='1', LP_NUM_THREADS='2')
        with (stage/'rviz.log').open('wb') as log:
            proc = subprocess.Popen(
                [sys.executable, '-B', str(Path(__file__).resolve()), folder, namespace],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                env=env, start_new_session=True)
        try:
            yield proc
        finally:
            # Never signal the controller, existing MoveIt, or unrelated RViz instances.
            if proc.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=.025)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


if __name__ == '__main__':
    directory = Path(sys.argv[1])
    argv = _arguments(json.loads((directory/'setup.json').read_text()), sys.argv[2], directory)
    os.execvp(argv[0], argv)
