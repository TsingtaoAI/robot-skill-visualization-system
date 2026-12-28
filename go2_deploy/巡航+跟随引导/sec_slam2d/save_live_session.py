"""Stop the named SEC session and export its last actual OccupancyGrid."""
import argparse,json,os,time,hashlib
from pathlib import Path
import numpy as np

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--session',required=True);a=ap.parse_args()
    root=Path(a.session).resolve();root.relative_to(Path('/home/unitree/nav_thesis_sec/slam2d_ws/live_sessions').resolve())
    if not (root/'live.json').exists():raise RuntimeError('Not a recorded SEC live session')
    out=root/'saved_map';out.mkdir(exist_ok=True);graph=dict(saved=False)
    state=json.loads((root/'live.json').read_text())
    # Serialize only the mapping graph, on its isolated domain. This is optional
    # for map-server navigation; failure must not prevent stopping the capture.
    if state.get('state')=='running':
        try:
            if os.environ.get('ROS_DOMAIN_ID')!='164' or os.environ.get('ROS_LOCALHOST_ONLY')!='1':raise RuntimeError('Wrong ROS domain for serialization')
            import rclpy
            from slam_toolbox.srv import SerializePoseGraph
            rclpy.init();n=rclpy.create_node('sec_save_live_result')
            try:
                service=None;deadline=time.monotonic()+2
                while time.monotonic()<deadline:
                    for name,types in n.get_service_names_and_types():
                        if 'slam_toolbox/srv/SerializePoseGraph' in types:service=name;break
                    if service:break
                    rclpy.spin_once(n,timeout_sec=.1)
                if service:
                    c=n.create_client(SerializePoseGraph,service)
                    if c.wait_for_service(timeout_sec=1):
                        req=SerializePoseGraph.Request();req.filename=str(out/'slam_graph');f=c.call_async(req);rclpy.spin_until_future_complete(n,f,timeout_sec=3)
                        if f.done():
                            response=f.result();files=list(out.glob('slam_graph*'));result=getattr(response,'result',None);graph=dict(service=service,result=None if result is None else int(result),saved=(result is None or int(result)==0) and len(files)==2 and all(p.stat().st_size>0 for p in files),files=[p.name for p in files])
                        else:graph['error']='Graph serialization timed out'
                    else:graph['error']='Graph service unavailable'
                else:graph['error']='Graph service not discovered'
            finally:n.destroy_node();rclpy.shutdown()
        except Exception as exc:graph['error']=str(exc)
    (root/'STOP').write_text('User requested stop and save\n')
    deadline=time.monotonic()+15
    while time.monotonic()<deadline:
        state=json.loads((root/'live.json').read_text())
        if state.get('state')=='stopped':break
        time.sleep(.2)
    if state.get('state')!='stopped':raise RuntimeError('Stop requested but not yet confirmed; do not claim stopped')
    if state.get('resume') and not state['resume'].get('confirmed'):raise RuntimeError('Resume canceled before alignment confirmation; parent map unchanged')
    m=state.get('map')
    if not m:raise RuntimeError('No actual OccupancyGrid to export')
    w,h=int(m['w']),int(m['h']);grid=np.asarray(m['data'],dtype=int).reshape(h,w)
    # ROS map_server trinary-compatible PGM: occupied=black, free=white,
    # unknown=205. Reverse rows because PGM starts at the image top.
    pix=np.full((h,w),205,dtype=np.uint8);pix[(grid>=0)&(grid<=19)]=254;pix[grid>=65]=0
    pgm=('P5\n# SEC actual SLAM occupancy grid\n%d %d\n255\n'%(w,h)).encode()+pix[::-1].tobytes();(out/'map.pgm').write_bytes(pgm)
    ox,oy=m['origin'];text='image: map.pgm\nmode: trinary\nresolution: '+repr(m['resolution'])+'\norigin: ['+repr(ox)+', '+repr(oy)+', 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n';(out/'map.yaml').write_text(text)
    (out/'occupancy_grid.json').write_text(json.dumps(m,separators=(',',':')))
    report=dict(session=str(root),saved_at=time.time(),state='stopped',width=w,height=h,resolution_m=m['resolution'],extent_m=[w*m['resolution'],h*m['resolution']],occupied_cells=int((grid>=65).sum()),free_cells=int(((grid>=0)&(grid<=19)).sum()),unknown_cells=int((grid<0).sum()),scans=state['scans'],emitted=state['emitted'],source_frames=state['source_frames'],elapsed_s=state['elapsed_s'],map_updates=state['map_updates'],final_pose_odom=state.get('pose'),final_pose_map=state.get('map_pose'),exit_codes=state.get('exit_codes'),mapping_error=state.get('error'),pose_graph=graph,navigation_acceptance=False,files={p.name:dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in out.iterdir() if p.is_file()})
    if state.get('resume'):
        report['parent_map_id']=state['resume']['parent_map_id'];report['resume']=state['resume'];report['waypoints_require_revalidation']=True
    (out/'save_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))

if __name__=='__main__':main()
