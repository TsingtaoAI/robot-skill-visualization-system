"""Permanent photo deletion confined to an existing inspection record.

No trash, copies or backups. Caller serializes with active job registration.
Only image filenames recorded in the manifest may be removed.
"""
import json
import os
from pathlib import Path
import re
import secrets
import time


def save(path, document):
    path=Path(path);temp=path.with_name(path.name+'.'+secrets.token_hex(4)+'.tmp')
    temp.write_text(json.dumps(document,ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(str(temp),str(path))


def delete_photos(root, observation_id, filenames):
    root=Path(root).resolve()
    if not isinstance(observation_id,str) or not re.fullmatch(r'obs_[0-9a-f]{20}',observation_id):
        raise ValueError('观察记录标识无效')
    if not isinstance(filenames,list) or not 1<=len(filenames)<=6:
        raise ValueError('请选择 1 至 6 张照片')
    if any(not isinstance(n,str) or not re.fullmatch(r'view_0[0-5]\.jpg',n) for n in filenames):
        raise ValueError('照片名称无效')
    if len(set(filenames))!=len(filenames):raise ValueError('照片选择不能重复')
    folder=root/observation_id
    if folder.is_symlink() or folder.resolve().parent!=root:raise ValueError('照片路径无效')
    manifest=folder/'manifest.json'
    if not manifest.is_file() or manifest.is_symlink():raise ValueError('观察记录不存在')
    data=json.loads(manifest.read_text(encoding='utf-8'))
    available={p['file'] for p in data.get('photos',[])}
    if not set(filenames)<=available:raise ValueError('照片已删除或不属于本记录，请刷新')
    for name in filenames:
        target=folder/name
        if target.is_symlink() or target.exists() and not target.is_file():
            raise ValueError('照片文件类型无效')
    deleted=[]
    try:
        for name in filenames:
            target=folder/name
            if target.exists():target.unlink()
            deleted.append(name)
    finally:
        if deleted:
            data['photos']=[p for p in data.get('photos',[]) if p['file'] not in deleted]
            data['deleted_photo_count']=data.get('deleted_photo_count',0)+len(deleted)
            data['photos_deleted_at']=time.time();data['coverage_complete']=False
            data['analysis_invalidated']=True
            for key in ('description','features','uncertain','speech'):data.pop(key,None)
            if not data['photos']:data['status']='photos_deleted'
            elif data.get('status')=='completed':data['status']='partial'
            save(manifest,data)
    return dict(deleted=deleted,remaining=len(data['photos']),permanent=True)


def reconcile_interrupted(root, nav, busy_ids=()):
    """Finalize unfinished records after cancel/session switch; never infer from stale status."""
    if time.time()-nav.get('wall_time',0)>5:return []
    obs=nav.get('inspection') or {};active_id=obs.get('id') if nav.get('motion_enabled') else None
    session=(nav.get('current') or {}).get('id');changed=[]
    for path in Path(root).glob('obs_*/manifest.json'):
        try:data=json.loads(path.read_text(encoding='utf-8'))
        except (OSError,ValueError):continue
        if data.get('status') not in ('capturing','analyzing') or data.get('id') in busy_ids:continue
        if data.get('id')==active_id and obs.get('phase') not in ('done','cancelled'):continue
        if data.get('session_id')==session and data.get('id')==obs.get('id'):
            reason=obs.get('error') or nav.get('message') or '观察任务已结束'
        else:reason='观察会话已结束或已切换'
        data.update(status='interrupted',finished_at=time.time(),error=reason,coverage_complete=False)
        save(path,data);changed.append(data['id'])
    return changed
