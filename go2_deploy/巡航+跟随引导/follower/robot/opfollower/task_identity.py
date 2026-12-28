"""One appearance association for a stable task identity across tracker IDs.

Embeddings stay in process memory. Frozen target templates are never replaced
by an unconfirmed candidate. Spatial evidence comes from the path coordinator.
"""
import math
import numpy as np
from .target import TargetSelection


def normalized(feature):
    if feature is None:return None
    v=np.asarray(feature,dtype=float)
    if v.shape!=(512,) or not np.isfinite(v).all():return None
    norm=np.linalg.norm(v)
    return v/norm if norm>.1 else None


class TaskIdentity(TargetSelection):
    def __init__(self,similarity=.82,margin=.10):
        super().__init__();self.threshold=similarity;self.margin=margin
        self.track_id=None;self.templates=[];self.last_box=None;self.rebound=False;self.frozen=False

    def select(self,track_id,tracks,features=None):
        super().select(track_id,tracks);self.track_id=track_id
        self.templates=[];self.rebound=False;self.last_box=None;self.frozen=False
        feature=normalized((features or {}).get(track_id))
        if feature is not None:self.templates.append(feature)

    def clear(self):
        super().clear();self.track_id=None;self.templates=[];self.last_box=None;self.rebound=False

    def score(self,feature):
        f=normalized(feature)
        return max(float(np.dot(t,f)) for t in self.templates) if f is not None and self.templates else None

    def reachable(self,track,context,stamp):
        if (context.get('target_id')!=self.selected or context.get('mode')!='search'
                or not 0<=stamp-context.get('updated',-100)<=.6):return False
        pose=context.get('pose');target=context.get('last_target');age=context.get('missing_s')
        if not pose or not target or age is None or not 0<=age<=15:return False
        bearing=pose[2]+math.atan2(context['cx']-track['u_px'],context['fx'])
        delta=np.asarray(target)-pose[:2];forward=float(np.dot(delta,[math.cos(bearing),math.sin(bearing)]))
        across=abs(float(np.dot(delta,[-math.sin(bearing),math.cos(bearing)])))
        uncertainty=context.get('uncertainty_m',1.)+1.5*age
        return forward>=-uncertainty and across<=uncertainty

    def update(self,tracks,stamp,sequence,features=None,context=None):
        features=features or {};context=context or {};self.rebound=False
        actual=[t for t in tracks if t['id']==self.track_id and t.get('observed',True)]
        matched=actual[0] if len(actual)==1 else None
        if matched and self.templates:
            score=self.score(features.get(self.track_id))
            # Low-confidence tracker continuation has no embedding: retain its
            # existing association, but never learn from it or create a new ID.
            if score is not None and score<self.threshold-.1:matched=None
        if matched is None and self.selected is not None and self.templates:
            candidates=[]
            for track in tracks:
                if not track.get('observed',True) or track.get('confidence',0)<.5:continue
                score=self.score(features.get(track['id']))
                if score is not None and self.reachable(track,context,stamp):candidates.append((score,track))
            candidates.sort(key=lambda p:p[0],reverse=True)
            if candidates and candidates[0][0]>=self.threshold and (
                    len(candidates)==1 or candidates[0][0]-candidates[1][0]>=self.margin):
                matched=candidates[0][1];self.track_id=matched['id'];self.rebound=True;self.frozen=True
        remapped=[]
        if matched is not None:
            f=normalized(features.get(self.track_id))
            # Learn additional viewpoints only on uninterrupted original-ID
            # tracking. Reacquired candidates cannot contaminate the template.
            if f is not None and not self.frozen and (not self.templates or self.score(f)>=self.threshold):
                if not self.templates:self.templates.append(f)
                elif len(self.templates)<5 and max(float(np.dot(t,f)) for t in self.templates)<.97:self.templates.append(f)
            remapped=[dict(matched,id=self.selected,track_id=self.track_id)]
            self.last_box=matched.get('box')
        result=super().update(remapped,stamp,sequence)
        result.update(track_id=self.track_id,reassociated=self.rebound,identity_kind='stable_task')
        return result
