"""Receding reference paths from the selected RGB-D person trail."""
import math

from .path_motion import sweep_free
from .rgbd import world_position
from .trial import finite

FOLLOW_GAP_M = 1.5
LOOKAHEAD_M = 1.6
MAX_SPEED_MPS = .25
MAX_YAW_RPS = .45
MAX_OBSERVATION_AGE_S = .4
ENTRY_LOOKAHEAD_M = .40  # Nav2 RPP minimum lookahead at the configured speed.


def visual_target(state, session, target_id, now):
    target = state.get('target') or {}
    detection = target.get('measurement') or {}
    intrinsics = state.get('camera_intrinsics') or {}
    stamp = state.get('capture_monotonic')
    if (state.get('session') != session or state.get('state') != 'observing'
            or target.get('id') != target_id or target.get('state') != 'visible'
            or detection.get('id') != target_id or not detection.get('observed')
            or not finite(stamp) or not 0 <= now-stamp <= MAX_OBSERVATION_AGE_S):
        return None
    width, fx, cx, pixel = (intrinsics.get('width'),intrinsics.get('fx'),
                             intrinsics.get('cx'),detection.get('u_px'))
    if not all(map(finite,(width,fx,cx,pixel))) or not (fx > 0 and 0 < cx < width and 0 <= pixel <= width):
        return None
    return width,fx,cx,pixel


def observed_person_position(state, session, target_id, now):
    target = state.get('target') or {}
    measure = state.get('measurement') or {}
    stamp = state.get('capture_monotonic')
    pose = state.get('robot_pose')
    if (state.get('session') != session or state.get('state') != 'observing'
            or target.get('id') != target_id or target.get('state') != 'visible'
            or not finite(stamp) or not 0 <= now-stamp <= MAX_OBSERVATION_AGE_S
            or not measure.get('valid')
            or not isinstance(pose, list) or len(pose) != 7 or not all(map(finite, pose))):
        raise ValueError('target_measurement_unavailable')
    return world_position(measure['optical_xyz'], pose, state['extrinsic'])


def target_position(state, session, target_id, now):
    person = observed_person_position(state,session,target_id,now)
    if state['measurement'].get('clipped') or state.get('record_state') not in ('recorded','stationary'):
        raise ValueError('target_measurement_unavailable')
    return person


def interpolate(a, b, fraction):
    return [x + fraction*(y-x) for x,y in zip(a,b)]


class RecordedReference:
    """Follow forward along one segment without jumping to a later crossing."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.segment = self.anchor = self.anchor_end = self.progress = None

    def path(self, state, pose):
        trail = state.get('trail') or []
        if not trail:
            return []
        segment = trail[-1]['segment']
        points = [(p['arc'],p['xy']) for p in trail if p['segment'] == segment]
        xy = list(pose[:2])
        if segment != self.segment:
            first_arc, first = points[0]
            distance = math.dist(xy, first)
            forward = (first[0]-xy[0])*math.cos(pose[3])+(first[1]-xy[1])*math.sin(pose[3])
            if forward < -.15:
                return []
            self.segment = segment
            self.anchor = (first_arc-distance,xy)
            self.anchor_end = first_arc
            self.progress = self.anchor[0]
        if points[0][0] == self.anchor_end:
            points.insert(0,self.anchor)
        if self.progress < points[0][0]-.15:
            return []
        # Only advance through nearby arc length, even if the trail loops back.
        minimum = max(points[0][0],self.progress)
        maximum = min(points[-1][0],minimum+.60)
        closest = None
        for (s0,a),(s1,b) in zip(points,points[1:]):
            if s1 <= s0 or s1 < minimum or s0 > maximum:
                continue
            dx,dy = b[0]-a[0],b[1]-a[1]
            length = s1-s0
            fraction = ((xy[0]-a[0])*dx+(xy[1]-a[1])*dy)/length**2
            arc = max(minimum,s0,min(maximum,s1,s0+fraction*length))
            point = interpolate(a,b,(arc-s0)/length)
            candidate = (math.dist(xy,point),arc,point)
            if closest is None or candidate[0] < closest[0]:
                closest = candidate
        if closest is None or closest[0] > .45:
            return []
        _, self.progress, projection = closest
        end = min(points[-1][0]-FOLLOW_GAP_M,self.progress+LOOKAHEAD_M)
        if end-self.progress < .25:
            return []
        path = [xy]
        if math.dist(xy,projection) > .025:
            path.append(projection)
        for (s0,a),(s1,b) in zip(points,points[1:]):
            low,high = max(self.progress,s0),min(end,s1)
            if high <= low:
                continue
            steps = math.ceil((high-low)/.10)
            for i in range(1,steps+1):
                arc = low+(high-low)*i/steps
                path.append(interpolate(a,b,(arc-s0)/(s1-s0)))
        return path


def safe_prefix(grid, path, pose):
    """Keep the checked part before an obstacle or unobserved cells."""
    if not path or not grid.footprint_free(pose[:2],pose[3]):
        return []
    accepted = [path[0]]
    length = 0.
    for a,b in zip(path,path[1:]):
        yaw = math.atan2(b[1]-a[1],b[0]-a[0])
        if not grid.footprint_free(a,yaw) or not grid.footprint_free(b,yaw):
            break
        accepted.append(b)
        length += math.dist(a,b)
    return accepted if length >= .25 else []


class ClosingDistance:
    """Conservative observation-age compensation without creating path points."""
    def __init__(self):
        self.previous = None
        self.closing = 0.

    def estimate(self, distance, stamp, now):
        if self.previous is None:
            self.previous = (stamp, distance)
        elif stamp > self.previous[0]:
            delta = stamp-self.previous[0]
            self.closing = min(1., max(0., (self.previous[1]-distance)/delta)) if delta <= .5 else 0.
            self.previous = (stamp, distance)
        return distance - self.closing*max(0., now-stamp)


class RecordedPathController:
    def __init__(self, session, target_id, yaw_solver_factory=None, yaw_deadband=.30):
        self.session, self.target_id = session, target_id
        self.reference = RecordedReference()
        self.closing = ClosingDistance()
        self.epochs = None
        self.last_plan = 0.
        self.plan = dict(state='starting_path_navigation',path=[])
        self.yaw_solver_factory = yaw_solver_factory
        self.yaw_deadband = yaw_deadband
        self.yaw_solver = None
        self.camera_model = None

    def close(self):
        if self.yaw_solver is not None:
            self.yaw_solver.close()
            self.yaw_solver = None
        self.camera_model = None

    def hold(self, runtime, reason):
        if runtime.active or runtime.planning:
            runtime.cancel()
        self.plan = dict(state=reason,path=[])
        self.last_plan = 0.
        return self.plan

    def turn(self, runtime, pose, yaw, mode):
        self.hold(runtime,mode)
        command = [0.,0.,yaw]
        if not sweep_free(runtime.grid,pose,command):
            self.plan['state'] = 'turn_footprint_blocked'
        else:
            self.plan.update(state=mode,turn_command=command)
        return self.plan

    def face_target(self, runtime, pose, image, waiting_reason):
        if image is None or self.yaw_solver_factory is None:
            return self.hold(runtime,waiting_reason)
        camera_model, error = image
        threshold = .030 if self.plan['state'] == 'turning_to_target' else .055
        if abs(error) < threshold:
            return self.hold(runtime,waiting_reason)
        if self.camera_model != camera_model:
            self.close()
            width,fx,cx = camera_model
            self.yaw_solver = self.yaw_solver_factory(fx,cx,width,MAX_YAW_RPS-self.yaw_deadband)
            self.camera_model = camera_model
        width,fx,cx = camera_model
        pixel = max(0.,min(width,cx+fx*math.tan(error)))
        limit = MAX_YAW_RPS-self.yaw_deadband
        measured_yaw = max(-limit,min(limit,runtime.measured_twist[1]))
        solved = self.yaw_solver.solve(pixel,measured_yaw)
        if not solved['ok']:
            return self.hold(runtime,'visual_yaw_unavailable')
        yaw = solved['yaw_rps']
        if abs(yaw) < 1e-4:
            return self.hold(runtime,waiting_reason)
        sdk_yaw = math.copysign(min(MAX_YAW_RPS,abs(yaw)+self.yaw_deadband),yaw)
        return self.turn(runtime,pose,sdk_yaw,'turning_to_target')

    def step(self, runtime, state, front, snapshot, now):
        target = state.get('target') or {}
        if state.get('session') != self.session or target.get('id') != self.target_id:
            raise ValueError('selected_target_changed_or_cleared')
        if target.get('state') == 'lost':
            raise ValueError('target_lost')
        pose = front.get('robot_pose')
        if (not pose or runtime.grid is None
                or not 0 <= now-front.get('received_monotonic',-100) <= .5
                or not 0 <= now-snapshot.get('received_monotonic',-100) <= .7):
            return self.hold(runtime,'waiting_lidar_map')
        epochs = (state.get('odom_epoch'),snapshot.get('epoch'))
        if epochs != self.epochs:
            self.reference.reset()
            self.closing = ClosingDistance()
            self.epochs = epochs
            self.hold(runtime,'starting_path_navigation')
        image = visual_target(state,self.session,self.target_id,now)
        if image is not None:
            width,fx,cx,pixel = image
            capture_pose = state.get('robot_pose')
            yaw_since_capture = pose[3]-capture_pose[2] if capture_pose and finite(capture_pose[2]) else 0.
            error = math.atan2(pixel-cx,fx)+math.atan2(math.sin(yaw_since_capture),math.cos(yaw_since_capture))
            image = ((width,fx,cx),error)
        try:
            person = target_position(state,self.session,self.target_id,now)
        except ValueError:
            return self.face_target(runtime,pose,image,'waiting_target_measurement')
        measured = math.dist(person,state['robot_pose'][:2])
        gap = min(math.dist(person,pose[:2]),self.closing.estimate(measured,state['capture_monotonic'],now))
        if gap <= FOLLOW_GAP_M:
            return self.face_target(runtime,pose,image,'following_gap_reached')
        # Keep the person in the field of view before continuing along the trail.
        edge_threshold = .09 if self.plan['state'] == 'turning_to_target' else .24
        if image is not None and abs(image[1]) >= edge_threshold:
            return self.face_target(runtime,pose,image,'waiting_recorded_path')
        if now-self.last_plan < .35:
            return self.plan
        path = self.reference.path(state,pose)
        if not path:
            return self.face_target(runtime,pose,image,'waiting_recorded_path')
        entry = next((p for p in path[1:] if math.dist(p,pose[:2]) >= ENTRY_LOOKAHEAD_M),path[-1])
        error = heading_error(pose,entry)
        threshold = .18 if self.plan['state'] == 'turning_to_path' else .45
        if abs(error) >= threshold:
            yaw = math.copysign(min(MAX_YAW_RPS,max(.35,1.6*abs(error))),error)
            return self.turn(runtime,pose,yaw,'turning_to_path')
        checked = safe_prefix(runtime.grid,path,pose)
        shortened = len(checked) < len(path)
        path = checked
        if not path:
            plan = self.face_target(runtime,pose,image,'path_footprint_blocked')
            if 'turn_command' in plan:
                return plan
        else:
            goal_tolerance = .05 if shortened else .20
            if not runtime.planning and (
                    not runtime.active or runtime.last_goal is None or math.dist(runtime.last_goal,path[-1]) > goal_tolerance):
                runtime.follow_reference(path)
            self.plan = dict(state='following_recorded_trail',path=path)
        self.last_plan = now
        return self.plan


def heading_error(pose,point):
    angle = math.atan2(point[1]-pose[1],point[0]-pose[0])-pose[3]
    return math.atan2(math.sin(angle),math.cos(angle))
