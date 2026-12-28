"""OP-Follower sections IV-A–D, from aligned RGB-D recordings to command replay."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

import numpy as np

from control import FollowController, paper_predictor
from opfollower.avoidance import Obstacle
from opfollower.depth import estimate_depth
from opfollower.geometry import Intrinsics, follow_state_bounds
from opfollower.rgbd import torso_depth


ROOT = Path(__file__).resolve().parent
CONTROL_PERIOD = .02


def export_world(args):
    from ultralytics import YOLOWorld

    with TemporaryDirectory() as directory:
        weights = Path(directory) / 'yolov8s-worldv2.pt'
        shutil.copyfile(ROOT / 'models' / weights.name, weights)
        model = YOLOWorld(weights)
        labels = ('person', 'chair')
        indices = [next(i for i, name in model.names.items() if name == label) for label in labels]
        model.model.txt_feats = model.model.txt_feats[:, indices, :].contiguous()
        model.model.model[-1].nc = len(labels)
        model.model.names = dict(enumerate(labels))
        exported = model.export(format='onnx', imgsz=(480, 640), device=args.device, opset=12,
                                simplify=False, dynamic=False, nms=False)
        shutil.copyfile(exported, args.output)


def rgbd_observations(perception, color, depth, camera, scale, stamp):
    people, obstacles, _ = perception.process(color, stamp)
    return measure_tracks(people, obstacles, depth, camera, scale)


def measure_tracks(people, obstacles, depth, camera, scale):
    if depth.shape != (camera.height, camera.width):
        raise ValueError('Depth must be aligned to the RGB intrinsics')
    observations = []
    for track in [*people, *obstacles]:
        if not track['observed']:
            continue
        label = track.get('label', 'person')
        if label == 'person':
            measured = torso_depth(depth, track['box'], scale)
            track['depth_reason'] = measured['reason']
            track['optical_depth_m'] = measured.get('optical_depth_m')
        else:
            measured = estimate_depth(depth, track['box'], camera, scale, crop=(0., 1., 0., 1.))
        if measured['valid']:
            observations.append(dict(id=track['id'], label=label, pixel=track['u_px'],
                                     depth_m=measured['optical_depth_m']))
    return observations


def selected_range(target, camera):
    """Publish only the selected person's current aligned measurement."""
    track = target.get('measurement')
    if track is None:
        return None
    depth = track['optical_depth_m']
    reason = track['depth_reason']
    lower, upper = follow_state_bounds(camera.width)
    if depth is not None and not lower[0] <= depth < upper[0]:
        reason = 'out_of_range'
    return dict(valid=depth is not None and reason != 'out_of_range',
                optical_depth_m=depth, reason=reason)


def capture(args):
    from opfollower.rgbd import RGBDSource

    config = json.loads((ROOT / 'config/trajectory_observation.json').read_text())
    camera = RGBDSource(ROOT, config['camera_serial'])
    colors, depths, timestamps = [], [], []
    try:
        while len(colors) < args.frames:
            meta, color, depth = camera.read()
            colors.append(color)
            depths.append(depth)
            timestamps.append(meta['capture_monotonic'])
            if len(colors) < args.frames:
                time.sleep(max(0., timestamps[-1] + .1 - time.monotonic()))
    finally:
        camera.close()
    np.savez_compressed(args.output, color=colors, depth=depths,
                        timestamps=np.asarray(timestamps) - timestamps[0], depth_scale=meta['depth_scale'],
                        intrinsics=[meta[k] for k in ('fx', 'fy', 'cx', 'cy')])


def perceive(args):
    from opfollower.perception import PaperPerception

    perception = PaperPerception(ROOT / 'models', device=args.device, detector='yolo_world', track_obstacles=True)
    with np.load(args.recording, allow_pickle=False) as data, args.output.open('w', encoding='utf-8') as output:
        camera = Intrinsics(*map(float, data['intrinsics']))
        scale = float(data['depth_scale'])
        output.write(json.dumps(dict(intrinsics=vars(camera))) + '\n')
        receipt = 0.
        seen = set()
        for stamp, color, depth in zip(data['timestamps'], data['color'], data['depth'], strict=True):
            began = time.perf_counter()
            observations = rgbd_observations(perception, color, depth, camera, scale, float(stamp))
            seen.update(track['id'] for track in observations if track['label'] == 'person')
            receipt = max(float(stamp) + time.perf_counter() - began, receipt)
            output.write(json.dumps(dict(capture_s=float(stamp), receipt_s=receipt, observations=observations)) + '\n')
    print(json.dumps(dict(person_ids=sorted(seen), measurements=str(args.output))))


class PaperFollow:
    def __init__(self, solver, camera, target_id):
        self.camera = camera
        self.target_id = target_id
        self.controller = FollowController(solver)
        self.controller.select(target_id)
        self.obstacles = {}

    def observe(self, frame):
        capture, receipt = frame['capture_s'], frame['receipt_s']
        if receipt - capture > self.controller.lease:
            return
        for track in frame['observations']:
            key = track['label'], track['id']
            if key == ('person', self.target_id):
                self.controller.observe(self.target_id, track['pixel'], track['depth_m'], capture, receipt)
                continue
            last, predictor = self.obstacles.get(key, (None, None))
            if last is None or capture - last > self.controller.lease:
                predictor = paper_predictor()
            predictor.observe(track['pixel'], track['depth_m'], receipt)
            self.obstacles[key] = capture, predictor

    def tick(self, now):
        self.obstacles = {key: item for key, item in self.obstacles.items()
                          if now - item[0] <= self.controller.lease}
        obstacles = []
        for _, predictor in self.obstacles.values():
            pixel, depth, pixel_speed, depth_speed = predictor.predict(now)['state']
            if depth <= 0.:
                continue
            slope = (self.camera.cx - pixel) / self.camera.fx
            obstacles.append(Obstacle((depth, slope * depth),
                                      (depth_speed, slope * depth_speed - pixel_speed * depth / self.camera.fx)))
        return self.controller.tick(now, obstacles)


def replay(args):
    from opfollower.nmpc import AcadosFollower

    with args.measurements.open(encoding='utf-8') as source:
        camera = Intrinsics(**json.loads(next(source))['intrinsics'])
        frames = [json.loads(line) for line in source]
    if not frames:
        raise ValueError('No RGB-D measurements to replay')
    os.environ.setdefault('ACADOS_SOURCE_DIR', str(ROOT / 'vendor/acados'))
    solver = AcadosFollower(camera, build_dir=args.build_dir, pixel_reference=320.)
    follow = PaperFollow(solver, camera, args.target_id)
    frame_index = 0
    started = frames[0]['capture_s']
    end = frames[-1]['receipt_s'] + follow.controller.lease + CONTROL_PERIOD
    solve_times = []
    tracking = 0
    steps = int(np.ceil((end - started) / CONTROL_PERIOD)) + 1
    with args.output.open('w', encoding='utf-8') as output:
        for step in range(steps):
            now = started + step * CONTROL_PERIOD
            while frame_index < len(frames) and frames[frame_index]['receipt_s'] <= now:
                follow.observe(frames[frame_index])
                frame_index += 1
            result = follow.tick(now)
            if 'solve_ms' in result:
                solve_times.append(result['solve_ms'])
            tracking += result['reason'] == 'tracking'
            output.write(json.dumps(dict(t=now, reason=result['reason'], command=result['command'].tolist(),
                                         avoidance_weight=result.get('avoidance', {}).get('weight', 0.))) + '\n')
    print(json.dumps(dict(control_hz=1 / CONTROL_PERIOD, steps=steps, tracking_steps=tracking,
                          solver_p95_ms=float(np.percentile(solve_times, 95)) if solve_times else None,
                          command_trace=str(args.output))))


class PaperNativeSolver:
    def __init__(self, camera):
        from opfollower.follow_nmpc import NativeFollowNmpc

        self.native = NativeFollowNmpc(ROOT, camera.fx, camera.cx, camera.width, paper=True)
        self.lower, self.upper = follow_state_bounds(camera.width)
        self.previous = np.zeros(2)

    def reset(self):
        self.native.reset()
        self.previous = np.zeros(2)

    def close(self):
        self.native.close()

    def solve(self, state):
        distance, pixel = state
        if not (self.lower[0] <= distance < self.upper[0] and self.lower[1] <= pixel <= self.upper[1]):
            return dict(ok=False, command=np.zeros(3))
        result = self.native.solve(distance, pixel, self.previous, self.native.spec['velocity_limit_mps'])
        return dict(result, command=np.array([result['velocity_mps'], 0., result['yaw_rps']]))


class PaperMotionPolicy:
    def __init__(self, solver, camera, observation, session, target_id):
        self.follow = PaperFollow(solver, camera, target_id)
        self.frame_path = observation / 'paper_frame.json'
        self.session = session
        self.target_id = target_id
        self.last_capture = None
        self.reason = 'no_fresh_metric_target'
        self.solver_report = None

    def hold(self):
        return [0., 0., 0.]

    def command(self, state, now):
        target = state.get('target') or {}
        if state.get('session') != self.session or target.get('id') != self.target_id:
            raise ValueError('selected_target_changed_or_cleared')
        if state.get('state') != 'observing' or state.get('controller') != 'op_follower_paper':
            raise ValueError('observation_ended')
        if target.get('state') == 'lost':
            raise ValueError('target_lost')
        # Use the same atomic snapshot as target selection and the UI.
        frame = state.get('paper_frame')
        if frame is None:
            try:
                frame = json.loads(self.frame_path.read_text())
            except (OSError, ValueError):
                frame = None
        if frame and frame['receipt_s'] <= now and (self.last_capture is None or frame['capture_s'] > self.last_capture):
            self.follow.observe(frame)
            self.last_capture = frame['capture_s']
        result = self.follow.tick(now)
        self.reason = result['reason']
        self.solver_report = dict(solve_ms=result.get('solve_ms'),
                                  avoidance_weight=result.get('avoidance', {}).get('weight', 0.))
        forward, lateral, yaw = result['command'].tolist()
        # Match the existing Go2 motion gate's lateral envelope.
        return [forward, max(-.20, min(.20, lateral)), yaw]


def shadow(args):
    """Run the asynchronous pipeline on the Jetson and log the proposed twist."""
    from opfollower.onboard import NativePerception
    from opfollower.rgbd import RGBDSource

    config = json.loads((ROOT / 'config/trajectory_observation.json').read_text())
    with ExitStack() as resources:
        camera_source = RGBDSource(ROOT, config['camera_serial'])
        resources.callback(camera_source.close)
        meta, _, _ = camera_source.read()
        camera = Intrinsics(*(meta[key] for key in ('fx', 'fy', 'cx', 'cy', 'width', 'height')))
        perception = NativePerception(ROOT / 'models', world_engine=args.world_engine)
        resources.callback(perception.close)
        solver = PaperNativeSolver(camera)
        resources.callback(solver.native.close)
        follow = PaperFollow(solver, camera, args.target_id)
        executor = resources.enter_context(ThreadPoolExecutor(max_workers=1))
        output = resources.enter_context(args.output.open('w', encoding='utf-8'))

        def sample():
            meta, color, depth = camera_source.read()
            stamp = meta['capture_monotonic']
            observations = rgbd_observations(perception, color, depth, camera, meta['depth_scale'], stamp)
            return dict(capture_s=stamp, receipt_s=time.monotonic(), observations=observations)

        started = next_tick = next_capture = time.monotonic()
        pending = None
        steps = frames = tracking = 0
        seen = set()
        try:
            while not args.seconds or time.monotonic() - started < args.seconds:
                if pending is not None and pending.done():
                    frame = pending.result()
                    follow.observe(frame)
                    pending = None
                    frames += 1
                    seen.update(t['id'] for t in frame['observations'] if t['label'] == 'person')
                now = time.monotonic()
                if pending is None and now >= next_capture:
                    pending = executor.submit(sample)
                    next_capture = now + .1
                result = follow.tick(now)
                steps += 1
                tracking += result['reason'] == 'tracking'
                output.write(json.dumps(dict(t=now - started, reason=result['reason'], command=result['command'].tolist(),
                                             avoidance_weight=result.get('avoidance', {}).get('weight', 0.))) + '\n')
                next_tick += CONTROL_PERIOD
                if next_tick < time.monotonic():
                    next_tick = time.monotonic()
                time.sleep(max(0., next_tick - time.monotonic()))
        except KeyboardInterrupt:
            pass
        print(json.dumps(dict(duration_s=time.monotonic() - started, ticks=steps, frames=frames,
                              tracking_ticks=tracking, person_ids=sorted(seen), command_trace=str(args.output))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    export = modes.add_parser('export-world', help='Export the paper’s YOLO-World prompts for Jetson TensorRT')
    export.add_argument('output', type=Path)
    export.add_argument('--device', default='cuda:0')
    export.set_defaults(run=export_world)
    record = modes.add_parser('capture', help='Record aligned D435i color/depth on the Go2')
    record.add_argument('output', type=Path)
    record.add_argument('--frames', type=int, default=50, choices=range(1, 301), metavar='1-300')
    record.set_defaults(run=capture)
    measure = modes.add_parser('perceive', help='Run YOLO-World, BoxMOT and RANSAC on an RGB-D recording')
    measure.add_argument('recording', type=Path)
    measure.add_argument('output', type=Path)
    measure.add_argument('--device', default='cuda:0')
    measure.set_defaults(run=perceive)
    control = modes.add_parser('replay', help='Replay KF, IBVS-NMPC and APF at 50 Hz')
    control.add_argument('measurements', type=Path)
    control.add_argument('output', type=Path)
    control.add_argument('--target-id', type=int, required=True)
    control.add_argument('--build-dir', type=Path, default=ROOT / 'build/paper_follow')
    control.set_defaults(run=replay)
    live = modes.add_parser('shadow', help='Run the paper pipeline on the Go2 and log velocity proposals')
    live.add_argument('output', type=Path)
    live.add_argument('--world-engine', type=Path, required=True)
    live.add_argument('--target-id', type=int)
    live.add_argument('--seconds', type=float, default=0.)
    live.set_defaults(run=shadow)
    args = parser.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
