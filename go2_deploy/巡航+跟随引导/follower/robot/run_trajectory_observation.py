"""RGB-D person observation and recorded trail only; no motion interface imported."""
import argparse,json,math,os,signal,struct,subprocess,time
from pathlib import Path
from opfollower.worker import atomic
from opfollower.person_trail import PersonTrail
from opfollower.rgbd import RGBDSource,torso_position,world_position
from opfollower.onboard import NativePerception,close_process,native_env
from opfollower.target import TargetSelection

def pose_at(history,stamp):
    poses=history.get('poses',[])
    for a,b in zip(poses,poses[1:]):
        if a[0]<=stamp<=b[0]:
            f=(stamp-a[0])/(b[0]-a[0]);dy=math.atan2(math.sin(b[3]-a[3]),math.cos(b[3]-a[3]))
            pose = [a[1]+f*(b[1]-a[1]),a[2]+f*(b[2]-a[2]),a[3]+f*dy]
            if len(a) == len(b) == 8:
                start, end = a[4:], b[4:]
                sign = -1 if sum(x*y for x, y in zip(start, end)) < 0 else 1
                attitude = [(1-f)*x + f*sign*y for x, y in zip(start, end)]
                length = math.sqrt(sum(v*v for v in attitude))
                pose.extend(v/length for v in attitude)
            return pose
    if poses:
        near=min(poses,key=lambda p:abs(p[0]-stamp))
        if abs(near[0]-stamp)<=.1:return near[1:]
    return None

def main():
    import fcntl
    from trajectory_control import trial_status
    ap=argparse.ArgumentParser();ap.add_argument('--session',required=True);ap.add_argument('--seconds',type=float,default=300)
    ap.add_argument('--paper',action='store_true');a=ap.parse_args()
    if not a.paper:ap.error('This distribution supports --paper only')
    if len(a.session)!=32 or any(c not in '0123456789abcdef' for c in a.session):ap.error('Invalid session')
    if a.seconds != 0 and not 1<=a.seconds<=600:ap.error('Use zero to observe until stopped, or 1–600 seconds')
    root=Path(__file__).resolve().parent;run=root/'runtime'/('trajectory_'+a.session);run.mkdir(exist_ok=True)
    lock=(root/'runtime/trajectory_worker.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    camera=perception=odom=preview_udp=None;log=None;frames=0;started=time.monotonic();stopping=[False]
    cfg=json.loads((root/'config/trajectory_observation.json').read_text());selection=TargetSelection();trail=PersonTrail(median_frames=3);last_command=None;last_epoch=None
    state=dict(session=a.session,state='loading',alive=True,motion_enabled=False,tracks=[],target=dict(state='unselected',id=None),trail=[],followable=[],extrinsic=cfg['extrinsic'])
    if a.paper:state['controller']='op_follower_paper'
    def publish(paper_frame=None, **kw):
        trial = trial_status(run)
        state.update(kw,updated=time.monotonic(),frames=frames,motion_trial=trial)
        state['motion_enabled'] = trial['active']
        snapshot = dict(state, paper_frame=paper_frame) if paper_frame is not None else state
        atomic(run/'status.json',json.dumps(snapshot,ensure_ascii=False,allow_nan=False).encode())
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,lambda *_:stopping.__setitem__(0,True))
    publish(message='正在按需加载 D435i 和人物检测')
    try:
        import cv2
        if a.paper:
            from opfollower.geometry import Intrinsics
            from run_paper_follow import measure_tracks, selected_range
            engine = root/'models/world_fp16.engine'
            # The CPU World model exceeds the control lease on Orin Nano.
            # Both GPU variants provide person and chair tracks to the same policy.
            model = engine if engine.is_file() else None
            perception = NativePerception(root/'models', world_engine=model, track_chairs=True)
            state['detector'] = 'YOLO-World' if model else 'YOLO26n'
            log = (run/'preview.log').open('wb')
        else:
            perception=NativePerception(root/'models',tracking_hz=cfg['max_fps'])
            env=native_env();env.update(ROS_DOMAIN_ID='0',ROS_LOCALHOST_ONLY='0',RMW_IMPLEMENTATION='rmw_cyclonedds_cpp',
                CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="eth0"/></Interfaces></General></Domain></CycloneDDS>')
            log=(run/'odom.log').open('wb')
            odom=subprocess.Popen(['bash','-c','source /opt/ros/foxy/setup.bash && source /home/unitree/cyclonedds_ws/install/local_setup.bash && exec /usr/bin/python3 "$@"',
                'trail-odom',str(root/'read_trail_odom.py'),'--output',str(run/'odom.json'),'--stop',str(run/'STOP')],env=env,stdout=log,stderr=log)
        camera = RGBDSource(root, cfg['camera_serial'])
        first, _, _ = camera.read()
        if a.paper:
            camera_model = Intrinsics(*(first[key] for key in ('fx','fy','cx','cy','width','height')))
        if (root/'config/follow_preview.key').exists():
            preview_udp=subprocess.Popen(['/usr/bin/python3',str(root/'preview_udp_server.py'),'--run',str(run)],env=dict(native_env(),PYTHONPATH=str(root/'py38'),PYTHONNOUSERSITE='1'),stdin=subprocess.DEVNULL,stdout=log,stderr=log)
        with (run/'observations.jsonl').open('a') as journal:
            while not stopping[0] and not (run/'STOP').exists() and (not a.seconds or time.monotonic()-started<a.seconds):
                began=time.monotonic();meta,image,depth=camera.read();stamp=meta['capture_monotonic'];frames+=1
                tracks,obstacles,timing=perception.process(image,stamp)
                try:
                    command=json.loads((run/'command.json').read_text())
                    if command.get('session')==a.session and command.get('id')!=last_command:
                        last_command=command['id']
                        if command['action']=='select':selection.select(command['track_id'],tracks);trail.reset(None)
                        elif command['action']=='clear':selection.clear();trail.reset(None)
                except (OSError,ValueError,KeyError):pass
                target=selection.update(tracks,stamp,frames);measure=None;record='waiting_target';pose=None
                frame = None
                if a.paper:
                    observations=measure_tracks(tracks,obstacles,depth,camera_model,meta['depth_scale'])
                    frame=dict(capture_s=stamp,receipt_s=time.monotonic(),observations=observations)
                    timing['capture_to_measurement_ms'] = (frame['receipt_s'] - stamp) * 1000
                    measure = selected_range(target, camera_model)
                    if measure is not None:
                        record = 'measured' if measure['valid'] else 'invalid_depth'
                    elif selection.selected is not None:record='target_missing'
                    for item in obstacles:
                        if item['observed']:
                            x1,y1,x2,y2=map(int,item['box'])
                            cv2.rectangle(image,(x1,y1),(x2,y2),(80,100,240),2)
                else:
                    for t in tracks:
                        if t['observed']:t['depth']=torso_position(depth,t['box'],meta)
                    try:history=json.loads((run/'odom.json').read_text())
                    except (OSError,ValueError):history={}
                    if history.get('epoch')!=last_epoch:
                        trail.reset(None);last_epoch=history.get('epoch')
                    pose = pose_at(history, stamp)
                    if target.get('measurement'):
                        measure = target['measurement'].get('depth')
                        if not measure or not measure['valid']:
                            record = 'invalid_depth'
                        elif measure['clipped']:
                            record = 'partial_target'
                        elif pose is None:
                            record = 'waiting_odom'
                        else:
                            xy=world_position(measure['optical_xyz'],pose,cfg['extrinsic'])
                            record=trail.observe((a.session,selection.selected,last_epoch),stamp,xy)
                    else:record='target_missing' if selection.selected is not None else 'waiting_target'
                # No extrapolated points or frontier goals are appended on a missed frame.
                points=trail.points[-500:];reference=trail.followable(cfg['follow_distance_m'])
                publish(state='observing',tracks=tracks,target=target,measurement=measure,record_state=record,paper_frame=frame,
                    trail=points,followable=reference[-500:],robot_pose=pose,odom_epoch=last_epoch,timing=timing,
                    capture_monotonic=stamp,width=640,height=480,depth_source='D435i aligned RGB-D',
                    message='OP-Follower' if a.paper else '观察并记录人物位置',camera_intrinsics=meta)
                for t in tracks:
                    b=list(map(int,t['box']));color=(70,210,80) if t['id']==selection.selected else (0,190,255)
                    cv2.rectangle(image,tuple(b[:2]),tuple(b[2:]),color,2);cv2.putText(image,str(t['id']),tuple(b[:2]),cv2.FONT_HERSHEY_SIMPLEX,.7,color,2)
                # Preview bandwidth is independent of full-resolution detection/depth.
                ok,jpg=cv2.imencode('.jpg',cv2.resize(image,(480,360)),[cv2.IMWRITE_JPEG_QUALITY,60])
                if ok:
                    encoded=json.dumps(state,ensure_ascii=False,allow_nan=False).encode();atomic(run/'preview.bin',struct.pack('<I',len(encoded))+encoded+jpg.tobytes())
                journal.write(json.dumps(dict(stamp=stamp,target=target,measurement=measure,pose=pose,record=record,points=len(points)),allow_nan=False)+'\n');journal.flush()
                time.sleep(max(0,1/(10 if a.paper else cfg['max_fps'])-(time.monotonic()-began)))
    except Exception as exc:
        publish(state='error',message=str(exc));raise
    finally:
        (run/'STOP_TRIAL').touch()
        # Release camera, GPU inference and passive odom even on error or timeout.
        for resource in (camera,perception):
            if resource:
                try:resource.close()
                except Exception:pass
        close_process(preview_udp);close_process(odom)
        if log:log.close()
        publish(alive=False,state='error' if state.get('state')=='error' else 'stopped',motion_enabled=False)
        lock.close()
if __name__=='__main__':main()
