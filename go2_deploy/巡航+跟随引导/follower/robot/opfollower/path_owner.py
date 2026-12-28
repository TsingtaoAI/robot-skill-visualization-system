"""Own the private Nav2 process tree and read its leased command proposal."""
import json
import math
import os
from pathlib import Path
import subprocess
import time
from .trial import finite


class PathOwner:
    def __init__(self,root,run):
        self.root=Path(root);self.run=Path(run);self.output=self.run/'path_status.json'
        self.stop_file=self.run/'STOP_PATH';self.process=None;self.log=None

    def start(self,session,target_id,front,recorded_trail=False):
        config=json.loads((self.root/'config/path_follow.json').read_text())
        env=os.environ.copy();env.update(ROS_DOMAIN_ID=str(config['ros_domain_id']),ROS_LOCALHOST_ONLY='0',
            RMW_IMPLEMENTATION='rmw_cyclonedds_cpp',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
            CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="lo"/></Interfaces><AllowMulticast>false</AllowMulticast></General><Discovery><ParticipantIndex>auto</ParticipantIndex><Peers><Peer Address="127.0.0.1"/></Peers></Discovery></Domain></CycloneDDS>')
        observation = self.root/'runtime'/(('trajectory_'+session) if recorded_trail else session)
        argv=['bash','-c','source /opt/ros/foxy/setup.bash && source /home/unitree/cyclonedds_ws/install/local_setup.bash && exec /usr/bin/python3 "$@"',
            'opf-path',str(self.root/'run_nav2_follow.py'),'--session',session,'--target-id',str(target_id),
              '--observation',str(observation),'--front',str(front),'--output',str(self.output),'--stop-file',str(self.stop_file)]
        if recorded_trail:
            argv.append('--recorded-trail')
        self.log=(self.run/'path.log').open('wb')
        self.process=subprocess.Popen(argv,cwd=self.root,env=env,stdin=subprocess.DEVNULL,stdout=self.log,stderr=subprocess.STDOUT)

    def stop(self):
        if self.process and self.process.poll() is None:
            self.stop_file.touch()
            try:self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.terminate();self.process.wait(timeout=10)
        if self.log:self.log.close();self.log=None


class PathCommandPolicy:
    def __init__(self,session,target_id,recorded_trail=False):
        self.session=session;self.target_id=target_id;self.owner=None;self.reason='starting_path_navigation';self.solver_report=None
        self.recorded_trail = recorded_trail
    def hold(self):return [0.,0.,0.]
    def update_front(self,front):pass
    def command(self,state,now):
        if state.get('session')!=self.session or (state.get('target') or {}).get('id')!=self.target_id:
            raise ValueError('selected_target_changed_or_cleared')
        report={}
        if self.owner is not None:
            try:report=json.loads(self.owner.output.read_text())
            except (OSError,ValueError):pass
            if self.owner.process.poll() is not None or report.get('state') == 'stopped':
                raise ValueError(report.get('reason') or 'path_navigation_exited')
        if self.recorded_trail:
            from .recorded_trail import target_position, visual_target
            if (state.get('state') != 'observing' or not finite(state.get('capture_monotonic'))
                    or now-state['capture_monotonic'] > 2.):
                raise ValueError('observation_ended')
            if state['target'].get('state') == 'lost':
                raise ValueError('target_lost')
            try:
                if report.get('reason') == 'turning_to_target':
                    if visual_target(state,self.session,self.target_id,now) is None:
                        raise ValueError('visual_target_unavailable')
                elif report.get('reason') not in ('turn_footprint_blocked','visual_yaw_unavailable'):
                    target_position(state,self.session,self.target_id,now)
            except ValueError:
                self.reason = 'waiting_target_measurement'
                return self.hold()
        if self.owner is None:return self.hold()
        self.solver_report=report;self.reason=report.get('reason','starting_path_navigation')
        expected_state = 'observing' if self.recorded_trail else 'running'
        if (report.get('state')!='running' or report.get('session')!=self.session or report.get('target_id')!=self.target_id
                or not finite(report.get('updated')) or not 0<=now-report['updated']<=.35
                or state.get('state')!=expected_state or not finite(state.get('capture_monotonic'))
                or not 0<=now-state['capture_monotonic']<=.4):
            self.reason='waiting_path_sensors';return self.hold()
        command=report.get('command')
        if not isinstance(command,list) or len(command)!=3 or not all(finite(v) for v in command):raise ValueError('invalid_path_command')
        v,vy,w=command
        if self.recorded_trail:
            from .recorded_trail import MAX_SPEED_MPS, MAX_YAW_RPS
            if not 0<=v<=MAX_SPEED_MPS+1e-6 or abs(vy)>1e-6 or abs(w)>MAX_YAW_RPS+1e-6:
                raise ValueError('path_command_exceeds_envelope')
            if self.reason in ('turning_to_target','turning_to_path') and v!=0.:
                raise ValueError('invalid_in_place_turn')
            if self.reason in ('turn_footprint_blocked','visual_yaw_unavailable'):
                return self.hold()
            return command
        if not 0<=v<=.450001 or abs(vy)>1e-6 or abs(w)>.500001:raise ValueError('path_command_exceeds_envelope')
        # Never increase a planned linear speed to overcome gait deadband.
        if v<.20:v=0.
        sdk=math.copysign(min(.8,abs(w)+.3),w) if abs(w)>.02 else 0.
        return [v,0.,sdk]
