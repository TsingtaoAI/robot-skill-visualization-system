"""Build a clean, unprivileged deployment tree. Never touch a running installation."""
from pathlib import Path
import argparse
import json
import os
import re
import shutil
import tempfile
from assets import ROOT,digest

def module(name,target):
    for f in sorted((ROOT/name).rglob('*.py')):
        relative=f.relative_to(ROOT/name)
        if any(x.startswith('.') or x in ('__pycache__','data','models','live_sessions') for x in relative.parts):
            continue
        if f.is_symlink() or f.name.startswith('test') or f.name in {'deploy.py','install_robot.py'}:
            continue
        dst=target/name/relative
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(f,dst)

def build(dest,follow,serial):
    if not re.fullmatch('[A-Za-z0-9_-]{4,40}',serial):
        raise ValueError('Invalid D435i serial')
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    table={l[66:]:l[:64] for l in (ROOT/'follower/SHA256SUMS').read_text(encoding='utf8').splitlines()}
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage=Path(tmp)/'nav_thesis_sec'
        app=stage/'slam2d_ws'
        runtime=stage/'person_runtime'
        for name in ('sec_slam2d','sec_common','sec_inspection','sec_lidar','sec_follow','sec_voice'):
            module(name,app)
        for name in ('sec_person','sec_common','sec_follow'):
            module(name,runtime/'onboard_code')
        (app/'live_sessions').mkdir()
        (app/'sec_camera').mkdir()
        shutil.copyfile(ROOT/'sec_console/camera_capture.py',app/'sec_camera/capture.py')
        shutil.copyfile(ROOT/'sec_console/mapping_parameters.yaml',app/'upstream_slam.yaml')
        (runtime/'models').mkdir()
        for name in ('yolo26n_fp16.engine','osnet_fp16.engine'):
            n='robot/models/'+name
            if digest(follow/n)!=table[n]:
                raise ValueError('Engine checksum mismatch: '+name)
            shutil.copyfile(follow/n,runtime/'models'/name)
        (runtime/'camera.env').write_text('GO2_SERIAL='+serial+'\n')
        stage.rename(dest)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--serial',required=True)
    p.add_argument('--target',type=Path,required=True)
    p.add_argument('--follow',type=Path,default=Path.home()/'Go2-Follow')
    a=p.parse_args()
    os.umask(0o077)
    build(a.target,a.follow,a.serial)
    print('Staged application sources. Build native components before installation.')

