"""Prepare external models and Jetson files without connecting to a robot."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parents[1]
ARCHIVE='Go2-Follow-Jetson-ARM64-compact.zip'
EXPECTED='b880b4de97bc221ecc3901b241ea0a0c560016f9d4fde5e2248d60d45a24a29a'
PREFIX='Go2-Follow/'

def digest(f):
    h=hashlib.sha256()
    with f.open('rb') as data:
        for b in iter(lambda:data.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()

def validate(z):
    sums=(ROOT/'follower/SHA256SUMS').read_bytes()
    if z.read(PREFIX+'SHA256SUMS')!=sums:
        raise ValueError('The local source and runtime manifests differ')
    table={line[66:]:line[:64] for line in sums.decode().splitlines()}
    for name in table:
        f=ROOT/'follower'/name
        if Path(name).is_absolute() or '..' in Path(name).parts or '\\' in name:
            raise ValueError(name)
        if f.exists() and digest(f)!=table[name]:
            raise ValueError('Bundled source mismatch: '+name)
    return table

def copy_one(z,table,name,out):
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():
        if out.is_file() and digest(out)==table[name]:
            return
        raise FileExistsError(out)
    with z.open(PREFIX+name) as src, out.open('xb') as target:
        shutil.copyfileobj(src,target,1024*1024)
    if digest(out)!=table[name]:
        raise ValueError('Damaged asset: '+name)

def prepare(archive,role,target):
    if digest(archive)!=EXPECTED:
        raise ValueError('Wrong / incomplete runtime archive')
    with zipfile.ZipFile(archive) as z:
        table=validate(z)
        if role=='check':
            print('Verified offline bundle, source and manifest.')
            return
        if role=='workstation':
            n='robot/models/osnet/osnet_x0_25_msmt17.onnx'
            copy_one(z,table,n,target/Path(n).name)
        elif role=='jetson':
            if target.exists():
                raise FileExistsError('Use a fresh directory: '+str(target))
            target.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as stage:
                dest=Path(stage)/'Go2-Follow'
                for name in table:
                    copy_one(z,table,name,dest/name)
                shutil.copyfile(ROOT/'follower/SHA256SUMS',dest/'SHA256SUMS')
                for name in ['install.sh','check.sh','robot/native/infer','robot/native/rgbd_capture']:
                    (dest/name).chmod(0o755)
                dest.rename(target)
        else:
            raise ValueError(role)
    print('Verified and prepared',target)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('role',choices=['workstation','jetson','check'])
    p.add_argument('archive',type=Path)
    p.add_argument('--target',type=Path)
    a=p.parse_args()
    default=ROOT/'_person_runtime' if a.role=='workstation' else Path.home()/'Go2-Follow'
    os.umask(0o077)
    prepare(a.archive,a.role,a.target or default)
if __name__=='__main__':
    main()

