"""Robot-local following and commissioning through the existing nav_gate.

Default is read-only: no SportClient instance. --execute requires an explicit
selected observation session. No stand-up, mode switch, auto-retry or navigation
takeover. Camera processing and the gate remain on board, independent of UI.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid
from opfollower.trial import TrialPolicy, TravelBudget


def read(path):
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def atomic(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False))
    temp.replace(path)


def drive_request(command,run_id,now,continuous=False):
    value=dict(kind='move',run_id=run_id,velocity=command,monotonic=now)
    # Existing gate accepts lateral commands only through its explicit profile.
    # 'protective' preserves this controller's exact validated twist (no Nav2
    # path shaping or changes to the shared navigation gate).
    if continuous:value['motion_profile']='protective'
    return value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--target-id', type=int, required=True)
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--reference-report')
    ap.add_argument('--continuous-follow',action='store_true',help='Explicit operator-started continuous follow with front lidar stop')
    ap.add_argument('--path-follow',action='store_true',help='Use the isolated odom Nav2 path follower')
    ap.add_argument('--recorded-trail',action='store_true',help='Follow the selected D435i trail')
    ap.add_argument('--paper',action='store_true',help='Use the OP-Follower RGB-D visual controller')
    ap.add_argument('--forward-probe-speed',type=float,
                    help='Supervised straight-line actuator probe, 0.20–0.30 m/s for at most one second')
    ap.add_argument('--translation-reference',help='Two scene anchors for a bounded joint forward/yaw trial')
    ap.add_argument('--same-person-reselected',action='store_true',
                    help='Operator confirms the newly selected target is the person used for these range anchors')
    ap.add_argument('--yaw-model', help='Explicit front camera model for yaw-only IBVS-NMPC')
    ap.add_argument('--seconds', type=float, default=10.)
    ap.add_argument('--stop-file')
    ap.add_argument('--status-file')
    ap.add_argument('--owner-pid', type=int)
    args = ap.parse_args()
    if not args.paper:ap.error('This distribution supports --paper only')
    if args.paper and (args.recorded_trail or args.path_follow or args.continuous_follow or args.yaw_model
                       or args.reference_report or args.translation_reference or args.forward_probe_speed is not None
                       or args.same_person_reselected):
        ap.error('OP-Follower uses its own observation and controller')
    if args.paper and (len(args.session)!=32 or any(c not in '0123456789abcdef' for c in args.session)):
        ap.error('Invalid OP-Follower session')
    trajectory = args.recorded_trail or args.paper
    continuous = args.continuous_follow or args.paper
    if args.path_follow and not args.continuous_follow:ap.error('Path follow requires continuous follow ownership')
    if args.recorded_trail and (not args.path_follow
                                or len(args.session)!=32 or any(c not in '0123456789abcdef' for c in args.session)):
        ap.error('Recorded trail following requires a valid observation session')
    if args.continuous_follow and ((not args.yaw_model and not args.path_follow) or args.reference_report or args.translation_reference
                                  or args.same_person_reselected or args.forward_probe_speed is not None):
        ap.error('Continuous follow requires only its yaw model and selected target')
    if args.forward_probe_speed is not None:
        if (not .2<=args.forward_probe_speed<=.3 or not 0<args.seconds<=1.
                or args.reference_report or args.translation_reference or args.yaw_model or args.same_person_reselected):
            ap.error('Forward response probe requires 0.20–0.30 m/s, at most 1 s, and no other controller options')
    if not (0 < args.seconds <= 15 or args.seconds == 0 and not (args.reference_report or args.translation_reference)):
        ap.error('Use 0–15 seconds; zero runs until stopped and is unavailable for distance-reference trials')
    if args.translation_reference and (args.reference_report or not args.yaw_model):
        ap.error('Joint forward trial requires --yaw-model and cannot use the old --reference-report')
    if args.same_person_reselected and not args.translation_reference:
        ap.error('Reselection confirmation applies only to scene-referenced forward trials')
    root = Path(__file__).resolve().parent
    if trajectory and args.execute and read(root/'config/trajectory_observation.json').get('motion_enabled') is not True:
        ap.error('Following disabled by configuration')
    observation = (root/'runtime'/(('trajectory_'+args.session) if trajectory else args.session)).resolve()
    if observation.parent != (root/'runtime').resolve():
        ap.error('Invalid observation session')
    reference = None
    if args.reference_report:
        report = read(Path(args.reference_report))
        if (report.get('session') != args.session
                or report.get('actual_distance_m') != 2. or report.get('target_ids') != [args.target_id]
                or report.get('unique_measurements', 0) < 16
                or not 0 <= report.get('stdev_m', 99) <= .20):
            ap.error('Need a verified stable 2 m measurement for this target')
        if time.time()-Path(args.reference_report).stat().st_mtime > 1800:
            ap.error('Reference is older than this commissioning session')
        reference = report['median_m']
    yaw_solver = None
    yaw_deadband = 0.
    if args.path_follow:
        from opfollower.path_owner import PathCommandPolicy
        policy=PathCommandPolicy(args.session,args.target_id,args.recorded_trail)
    elif args.yaw_model:
        if reference is not None:ap.error('Yaw NMPC is a rotation-only stage')
        camera = read(Path(args.yaw_model))
        yaw_deadband = camera.get('actuator_deadband_rps',0.)
        if args.continuous_follow:
            from opfollower.continuous import ContinuousFollowPolicy
            from opfollower.follow_nmpc import NativeFollowNmpc
            yaw_solver=NativeFollowNmpc(root,camera['fx'],camera['cx'],camera['width'],continuous=True)
            policy=ContinuousFollowPolicy(args.session,args.target_id,yaw_solver,
                read(root/'config/continuous_follow.json'),yaw_deadband)
        elif args.translation_reference:
            from opfollower.translation import SceneRangeReference,ForwardTrialPolicy
            from opfollower.follow_nmpc import NativeFollowNmpc
            anchors=read(Path(args.translation_reference))
            scene=SceneRangeReference(anchors['near'],anchors['far'])
            if args.same_person_reselected:scene.bind_reselected_person(args.session,args.target_id,True)
            yaw_solver=NativeFollowNmpc(root,camera['fx'],camera['cx'],camera['width'])
            policy=ForwardTrialPolicy(args.session,args.target_id,scene,yaw_solver,yaw_deadband)
        else:
            from opfollower.yaw_nmpc import NativeYawNmpc
            yaw_solver = NativeYawNmpc(root,camera['fx'],camera['cx'],camera['width'],
                                      yaw_limit_rps=.8-yaw_deadband)
    if args.forward_probe_speed is not None:
        from opfollower.forward_probe import ForwardResponsePolicy
        policy=ForwardResponsePolicy(args.session,args.target_id,args.forward_probe_speed)
    elif not args.translation_reference and not continuous:
        policy = TrialPolicy(args.session, args.target_id, reference, yaw_solver=yaw_solver,
                             yaw_deadband=yaw_deadband)
    controller=('ibvs_nmpc_continuous' if args.continuous_follow else
                'forward_response_probe' if args.forward_probe_speed is not None else
                'ibvs_nmpc_forward_trial' if args.translation_reference else
                'ibvs_nmpc_yaw' if yaw_solver else 'fixed_yaw_baseline')
    if args.path_follow:controller='nav2_local_path_follow'
    if args.recorded_trail:controller='nav2_recorded_trail'
    if args.paper:
        from opfollower.geometry import Intrinsics
        from run_paper_follow import PaperMotionPolicy, PaperNativeSolver
        metadata = read(observation/'status.json')['camera_intrinsics']
        camera = Intrinsics(*(metadata[key] for key in ('fx','fy','cx','cy','width','height')))
        yaw_solver = PaperNativeSolver(camera)
        policy = PaperMotionPolicy(yaw_solver,camera,observation,args.session,args.target_id)
        controller = 'op_follower_paper'
    if args.execute:
        policy.command(read(observation/'status.json'), time.monotonic())
        policy.hold() # Validation did not apply a motion command.
    navroot = Path('/home/unitree/nav_thesis_sec/slam2d_ws')
    trial = navroot/'live_sessions'/('follow_trial_'+uuid.uuid4().hex)
    trial.mkdir()
    output = Path(args.status_file).resolve() if args.status_file else root/'runtime'/'follow_trial.json'
    stop_file = Path(args.stop_file).resolve() if args.stop_file else root/'runtime'/'STOP_FOLLOW_TRIAL'
    for path in (output, stop_file):
        path.relative_to((root/'runtime').resolve())
    env = os.environ.copy()
    env['PYTHONPATH'] = str(root/'gate')+':'+str(root/'py38')
    env['LD_LIBRARY_PATH'] = str(root/'dds/lib')+':'+str(root/'libs')
    argv = ['/usr/bin/python3', '-S', '-B', '-m', 'sec_slam2d.nav_gate', '--session', str(trial)]
    if not args.execute:
        argv.append('--observe-only')
    running = [True]
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda *_: running.__setitem__(0, False))
    gate = None
    lidar = None
    path_owner = None
    result = 'starting'
    budget = TravelBudget(yaw_only=reference is None and not args.translation_reference and args.forward_probe_speed is None)
    count = 0
    nonzero = 0
    last_body = None
    last_body_at = time.monotonic()
    started = time.monotonic()
    armed = None
    previous = started
    last_command = [0., 0., 0.]
    log = (trial/'policy.jsonl').open('w', buffering=1)
    try:
        if args.continuous_follow:
            from opfollower.lidar_owner import LidarOwner
            lidar_run=root/'runtime'/('front_lidar_'+trial.name);lidar_run.mkdir()
            lidar=LidarOwner(root,lidar_run);lidar.start(local_map=args.path_follow)
            if args.path_follow:
                from opfollower.path_owner import PathOwner
                path_owner=PathOwner(root,lidar_run);path_owner.start(args.session,args.target_id,lidar.output,args.recorded_trail)
                policy.owner=path_owner
        with (trial/'gate.log').open('w') as gate_log:
            gate = subprocess.Popen(argv, cwd=root/'gate', env=env, stdin=subprocess.DEVNULL,
                                    stdout=gate_log, stderr=gate_log)
        print(json.dumps(dict(trial=str(trial), execute=args.execute)), flush=True)
        while running[0] and not stop_file.exists() and not (trajectory and (observation/'STOP').exists()):
            if args.owner_pid is not None and os.getppid() != args.owner_pid:
                result = 'workbench_exited'
                break
            now = time.monotonic()
            budget.account(last_command, now-previous)
            previous = now
            if gate.poll() is not None:
                if 'BlockingIOError' in (trial/'gate.log').read_text(errors='replace'):
                    raise RuntimeError('motion_control_busy')
                raise RuntimeError('Existing gate unavailable; see '+str(trial/'gate.log'))
            body = read(trial/'body.json')
            if body.get('wall_time') != last_body:
                last_body, last_body_at = body.get('wall_time'), now
                if armed is not None:
                    sport = body.get('sport') or {}
                    budget.observe(sport.get('position', []), (sport.get('rpy') or [None]*3)[2])
            if armed is None:
                if body.get('ready'):
                    sport = body['sport']
                    if max(abs(v) for v in sport['velocity']) > .05:
                        raise RuntimeError('Robot must be stationary before the trial')
                    budget.observe(sport['position'], sport['rpy'][2])
                    armed = now
                elif now-started > 8:
                    raise RuntimeError(body.get('inhibit') or 'No body telemetry')
                else:
                    time.sleep(.05)
                    continue
            if (not body.get('ready') or now-last_body_at > .5 or body.get('blocked_runs')):
                raise RuntimeError(body.get('inhibit') or str(body.get('last_stop')) or 'Body/gate unavailable')
            exhausted=not continuous and budget.exhausted()
            if (args.seconds > 0 and now-armed >= args.seconds) or exhausted:
                result = 'travel_limit_reached' if exhausted else 'bounded_trial_complete'
                break
            observation_reason = 'tracking'
            observation_state = read(observation/'status.json')
            try:
                if lidar:
                    if lidar.process.poll() is not None:raise RuntimeError('Front lidar reader exited')
                    policy.update_front(read(lidar.output))
                command = policy.command(observation_state, time.monotonic())
                observation_reason=getattr(policy,'reason','tracking')
            except ValueError as exc:
                if args.execute:
                    log.write(json.dumps(dict(event='invalid_observation', reason=str(exc),
                        state=observation_state.get('state'), target=observation_state.get('target'),
                        capture_monotonic=observation_state.get('capture_monotonic'),
                        now=time.monotonic()))+'\n')
                    raise
                command = [0., 0., 0.]
                observation_reason = str(exc)
            if args.execute:
                atomic(trial/'drive.json',drive_request(command,trial.name,time.monotonic(),continuous))
                count += 1
                nonzero += int(any(command))
                last_command = command
            else:
                last_command = [0., 0., 0.]
            state = dict(state='running', execute=args.execute, command=command,
                         observation_reason=observation_reason,
                         controller=controller,
                         solver=policy.solver_report,
                         target_id=args.target_id, observation_session=args.session,
                         range_reference_target_id=scene.calibration_target_id if args.translation_reference else None,
                         reference_reselected=args.same_person_reselected,
                         front_lidar=read(lidar.output) if lidar else None,
                         observation=dict(capture_monotonic=observation_state.get('capture_monotonic'),
                             camera_epoch=observation_state.get('camera_epoch'),
                             target=observation_state.get('target'),range_estimate=observation_state.get('range_estimate')),
                         body=dict(wall_time=body.get('wall_time'),sport=body.get('sport')),
                         elapsed_s=now-armed, motion_session=str(trial), updated=now,
                         distance_m=budget.distance, displacement_m=budget.displacement,
                         commanded_distance_m=budget.commanded_distance,
                         yaw_rad=budget.angle, commanded_yaw_rad=budget.commanded_angle,
                         sent=count, nonzero=nonzero)
            atomic(output, state)
            log.write(json.dumps(state)+'\n')
            time.sleep(max(0.,.02-(time.monotonic()-now)) if args.paper else .05)
        else:
            result = 'operator_stopped'
    except Exception as exc:
        result = 'stopped: '+str(exc)
    finally:
        if args.execute:
            atomic(trial/'drive.json', dict(kind='stop', monotonic=time.monotonic()))
        (trial/'STOP_GATE').touch()
        if gate is not None:
            try:
                gate.wait(timeout=3)
            except subprocess.TimeoutExpired:
                gate.terminate()
                try:
                    gate.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    gate.kill()
                    gate.wait()
        log.close()
        if path_owner is not None:path_owner.stop()
        if lidar is not None:lidar.stop()
        if yaw_solver is not None:yaw_solver.close()
        state = dict(state='stopped', result=result, execute=args.execute, sent=count,
                     controller=controller,
                     nonzero=nonzero, motion_session=str(trial), updated=time.monotonic(),
                     distance_m=budget.distance, displacement_m=budget.displacement,
                     commanded_distance_m=budget.commanded_distance,
                     yaw_rad=budget.angle, commanded_yaw_rad=budget.commanded_angle)
        atomic(output, state)
        print(json.dumps(state, ensure_ascii=False), flush=True)
    return 0 if result in ('bounded_trial_complete', 'operator_stopped', 'travel_limit_reached') else 1


if __name__ == '__main__':
    sys.exit(main())
