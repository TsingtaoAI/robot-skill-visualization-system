"""Bounded file-only ICP preview, isolated from ROS localization and actuation."""
import argparse,json,os,time
from pathlib import Path
from .icp_refinement import ICPRefinement

class ReadOnlyAMCL:
    def refine_pose(self,pose):
        raise RuntimeError('Manual ICP preview cannot change localization')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--session',required=True);parser.add_argument('--request-id',required=True);args=parser.parse_args()
    root=Path(args.session);request=json.loads((root/'ICP_REQUEST.json').read_text())
    if request.get('id')!=args.request_id or request.get('session_id')!=root.name or request.get('apply') is not False:
        raise RuntimeError('Only an explicit read-only preview is accepted')
    os.nice(10)
    worker=ICPRefinement(json.loads((root/'parent_map/occupancy_grid.json').read_text()),root)
    until=time.monotonic()+6.
    try:
        while time.monotonic()<until:
            local=json.loads((root/'live.json').read_text())
            if time.time()-local.get('wall_time',0)>1.5:
                raise RuntimeError('定位数据已过期，停止手动对比')
            result=worker.tick(local,ReadOnlyAMCL())
            # Publish intermediate preview progress without touching localization.
            path=root/'ICP_RESULT.json';temp=path.with_suffix('.preview.tmp')
            temp.write_text(json.dumps(result));temp.replace(path)
            if worker.request is None:return
            time.sleep(.15)
        worker.finish('rejected','手动 ICP 对比超时')
    except Exception as exc:
        worker.result.update(id=args.request_id,apply=False,applied=False)
        worker.finish('rejected','手动 ICP 对比结束：'+str(exc)[:160])

if __name__=='__main__':main()
