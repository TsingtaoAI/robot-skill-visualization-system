"""Configure a single front D435i. Never opens the camera or connects to DDS."""
from pathlib import Path
import argparse, fcntl, json, math, os, re, shutil, subprocess, sys, tempfile
R=Path(__file__).resolve().parents[1]/'robot'
sys.path.insert(0,str(R))
from trajectory_control import alive, trial_status
cfg_path=R/'config/trajectory_observation.json'
template=R/'generated/paper'
def read(f):
    return json.loads(f.read_bytes())
def store(f,obj):
    tmp=f.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(f)

def test_solver(root,fx,cx,width):
    from opfollower.follow_nmpc import NativeFollowNmpc
    solver=NativeFollowNmpc(root,fx,cx,width,paper=True)
    try:
        for depth,u,sign in [(3.75,320,0),(2,130,1),(2,510,-1)]:
            solver.reset()
            out=solver.solve(depth,u,(0.,0.),.8)
            if not out['ok'] or (sign and out['yaw_rps']*sign<=0) or (sign==0 and out['velocity_mps']<=.2):
                raise RuntimeError('Solver failed synthetic check: '+repr(out))
    finally:
        solver.close()

def rebuild(fx,cx,width,publish):
    """Rebind only the two camera constants and the derivative in CasADi C."""
    if not (width==640 and math.isfinite(fx) and fx>0 and 0<cx<width):
        raise ValueError('无效的相机内参')
    spec=read(template/'base.json')
    oldfx,oldcx,_=spec['camera']
    params=[fx,cx,width]
    if publish and params==read(R/'native/paper_solver.json')['camera']:
        test_solver(R,*params)
        print('内参匹配，现有求解器验证通过。')
        return
    with tempfile.TemporaryDirectory(dir=R/'runtime') as tmp:
        dest=Path(tmp)
        (dest/'vendor').symlink_to(R/'vendor',target_is_directory=True)
        (dest/'native').mkdir()
        b=dest/'src'
        shutil.copytree(template,b)
        replacements=[(oldfx,fx,2),(oldcx,cx,2),(1./oldfx,1./fx,1)]
        files=list((b/'opf_body_ibvs_model').glob('*.c'))
        counts=[0,0,0]
        for f in files:
            src=f.read_text()
            for i,(old,new,_) in enumerate(replacements):
                key='=%.16e;'%old
                counts[i]+=src.count(key)
                src=src.replace(key,'=%.16e;'%new)
            f.write_text(src)
        if counts!=[n for _,_,n in replacements]:
            raise RuntimeError('模板不兼容，停止适配')
        lib=R/'vendor/acados'
        inc=lib/'include'
        out=dest/'native/libopf_paper.so'
        sources=files+sorted((b/'opf_body_ibvs_cost').glob('*.c'))+[b/('acados_solver_'+spec['symbol_prefix']+'.c')]
        args=['gcc','-std=c99','-O2','-shared','-fPIC']
        args+=['-I'+str(p) for p in (b,inc,inc/'acados',inc/'blasfeo/include',inc/'hpipm/include')]
        args+=list(map(str,sources))+['-L'+str(lib/'lib'),'-Wl,-rpath,$ORIGIN/../vendor/acados/lib','-lacados','-lhpipm','-lblasfeo','-lm','-o',str(out)]
        subprocess.run(args,cwd=b,check=True)
        spec['camera']=params
        metadata=dest/'native/paper_solver.json'
        store(metadata,spec)
        test_solver(dest,*params)
        if publish:
            out.replace(R/'native'/out.name)
            metadata.replace(R/'native'/metadata.name)
        print('求解器编译和三个合成场景通过。', '已更新。' if publish else '自检未替换文件。')

def main():
    ap=argparse.ArgumentParser()
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--serial')
    group.add_argument('--bind',action='store_true')
    group.add_argument('--disable-motion',action='store_true')
    group.add_argument('--self-test',action='store_true')
    ap.add_argument('--enable-motion',action='store_true')
    ap.add_argument('--front-confirmed',action='store_true')
    a=ap.parse_args()
    if a.enable_motion and not (a.bind and a.front_confirmed):
        ap.error('启用运动前需确认 D435i 朝前并适配内参')
    if not (R/'python/bin/python3').exists() or sys.version_info[:2]!=(3,11):
        ap.error('请使用 robot/python/bin/python3')
    if a.self_test:
        rebuild(610.,321.,640,False)
        return
    runtime=R/'runtime'
    with (runtime/'trajectory_control.lock').open('a') as lock, (runtime/'trajectory_worker.lock').open('a') as worker:
        fcntl.flock(lock,fcntl.LOCK_EX)
        pointer=runtime/'trajectory_active.json'
        ref=read(pointer) if pointer.exists() else {}
        sid=ref.get('session','')
        if sid and not re.fullmatch('[0-9a-f]{32}',sid):
            ap.error('观察会话无效')
        run=runtime/('trajectory_'+sid)
        if alive(ref) or trial_status(run)['active']:
            ap.error('请先停止跟随并结束观察')
        fcntl.flock(worker,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=read(cfg_path)
        cfg['motion_enabled']=False
        if a.serial:
            if not re.fullmatch('[A-Za-z0-9_-]{4,40}',a.serial):
                ap.error('请填写实际 RealSense 序列号')
            cfg.update(camera_serial=a.serial,previous_session=sid)
            store(cfg_path,cfg)
            print('序列号已保存。运动关闭。请启动观察，确认画面及深度后结束观察。')
        elif a.disable_motion:
            store(cfg_path,cfg)
            print('运动已关闭。')
        else:
            store(cfg_path,cfg)
            if not cfg['camera_serial'] or not sid or sid==cfg.get('previous_session') or not (run/'status.json').is_file():
                ap.error('请设置序列号后重新启动观察，再结束观察')
            state=read(run/'status.json')
            meta=state.get('camera_intrinsics') or {}
            if (state.get('state')!='stopped' or state.get('session')!=sid or state.get('controller')!='op_follower_paper'
                    or meta.get('height')!=480 or meta.get('width')!=640 or not state.get('frames')):
                ap.error('需要一次正常结束、带有效内参的 640×480 观察')
            rebuild(meta['fx'],meta['cx'],meta['width'],True)
            if a.enable_motion:
                cfg['motion_enabled']=True
                store(cfg_path,cfg)
                print('已允许人工确认后开始跟随。尚未启动任何动作。')
            else:
                print('仍为只观察模式。')

if __name__=='__main__':main()

