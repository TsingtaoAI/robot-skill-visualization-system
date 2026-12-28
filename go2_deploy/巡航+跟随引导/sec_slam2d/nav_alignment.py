"""Navigation-only map consistency with bounded foreground-occlusion rejection.

This scores observations; it never alters a scan, map, pose or obstacle input.
Unmatched points are retained unless a ray crosses known free space to a mapped
surface substantially behind the return. This is NOT semantic person detection.
"""
import math
import numpy as np
from .resume_support import Alignment
from .nav_translation_constraint import translation_profile

SCORING_REVISION='occlusion_weighted_v2'


def occlusion_allowed(localization):
    d=localization or {};p=d.get('particles') or {}
    vals=[d.get('std_xy_m'),d.get('std_yaw_deg'),p.get('fraction')]
    return bool(d.get('initialized') and d.get('fresh') and
                all(type(v) in (int,float) and math.isfinite(v) for v in vals) and
                0<=vals[0]<=.30 and 0<=vals[1]<=15. and .85<=vals[2]<=1.)


class NavigationAlignment(Alignment):
    def __init__(self,grid):
        super().__init__(grid)
        self.cells=np.asarray(grid['data']).reshape(grid['h'],grid['w'])
        self.origin=np.asarray(grid['origin'],dtype=float)
        # Half-cell ray steps; unknown and uncertain cells terminate a ray.
        self.steps=np.arange(0.,10.+grid['resolution']/2,grid['resolution']/2)

    def expected_ranges(self,directions,pose):
        result=np.full(len(directions),np.nan)
        g=self.grid
        for start in range(0,len(directions),128):
            ends=np.asarray(pose[:2])+directions[start:start+128,None,:]*self.steps[None,:,None]
            ij=np.floor((ends-self.origin)/g['resolution']).astype(int)
            x,y=ij[:,:,0],ij[:,:,1]
            valid=(x>=0)&(x<g['w'])&(y>=0)&(y<g['h'])
            cells=np.full(x.shape,-1,dtype=np.int16);cells[valid]=self.cells[y[valid],x[valid]]
            blocked=(cells<0)|(cells>19)
            first=np.argmax(blocked,axis=1);rows=np.arange(len(first))
            wall=blocked.any(axis=1)&(cells[rows,first]>=65)
            result[start:start+len(first)]=np.where(wall,self.steps[first],np.nan)
        return result

    def evaluate(self,xy,pose,allow_occlusion=False):
        p,delta,world,ij,valid,distances=self.project(xy,pose)
        raw=self.summarize(world,distances)
        n=len(p)
        raw.update(model=SCORING_REVISION,raw_ratio=raw['ratio'],raw_median_m=raw['median_m'],
                   eligible_points=n,support_points=0,support_sectors=0,
                   excluded_points=0,occluded_fraction=0.,occlusion_candidate_fraction=0.,
                   occlusion_applied=False,exclusion_allowed=bool(allow_occlusion))
        raw['tracking_structure']=dict(ready=False,reason='固定结构证据不足')
        raw['translation_constraint']=dict(valid=False,reason='固定结构证据不足',directions=[])
        if not n:
            raw.update(geometry_ready=False,reason='定位检查没有有效雷达回波');return raw
        x,y=ij[:,0],ij[:,1];values=np.full(n,-1)
        values[valid]=self.cells[y[valid],x[valid]]
        matched=distances<=.20
        sectors=np.floor((np.arctan2(delta[:,1],delta[:,0])+math.pi)/(math.pi/4)).astype(int)%8
        # At least 5 matched returns per supported angular sector.
        supported=int(np.sum(np.bincount(sectors[matched],minlength=8)>=5))
        raw.update(support_points=int(matched.sum()),support_sectors=supported)
        ranges=np.linalg.norm(p,axis=1)
        candidates=np.zeros(n,dtype=bool)
        if allow_occlusion:
            eligible=(~matched)&(values>=0)&(values<=19)&(ranges>=.1)
            if eligible.any():
                expected=self.expected_ranges(delta[eligible]/ranges[eligible,None],pose)
                candidates[eligible]=np.isfinite(expected)&(expected-ranges[eligible]>=.40)
        # Separate tracking evidence from the conservative startup score.
        # Only ray-proven foreground occlusion is excluded here. Unknown space,
        # unexplained residuals and off-map returns continue to count against it.
        retained_structure=~candidates
        structure_count=int(retained_structure.sum())
        structure_ratio=float(matched.sum()/max(1,structure_count))
        structure_median=float(np.median(distances[retained_structure])) if structure_count else None
        structure_spread=0.
        if matched.sum()>=3:
            covariance=np.cov(world[matched].T)
            structure_spread=float(math.sqrt(max(0.,np.linalg.eigvalsh(covariance)[0])))
        structure_ready=bool(allow_occlusion and structure_count>=60 and
            matched.sum()>=60 and supported>=3 and structure_ratio>=.80 and
            structure_median is not None and structure_median<=.10 and structure_spread>=.20)
        raw['tracking_structure']=dict(ready=structure_ready,retained_points=structure_count,
            matched_points=int(matched.sum()),ratio=structure_ratio,median_m=structure_median,
            support_sectors=supported,minor_spread_m=structure_spread,
            foreground_points=int(candidates.sum()),
            reason='未遮挡固定结构吻合' if structure_ready else '未遮挡固定结构证据不足')
        if matched.sum()>=60:
            raw['translation_constraint']=translation_profile(world[retained_structure],self.distance,self.grid)
        candidate_fraction=float(candidates.mean())
        raw['occlusion_candidate_fraction']=candidate_fraction
        # Never turn a handful of surviving matches into a convincing score.
        evidence=matched.sum()>=60 and supported>=3 and raw['raw_ratio']>=.45
        apply=bool(candidates.any() and evidence)
        weights=np.ones(n,dtype=float)
        excluded_weight=min(float(candidates.sum()),.40*n) if apply else 0.
        if apply:weights[candidates]=1.-excluded_weight/float(candidates.sum())
        effective=float(weights.sum());ratio=float(weights[matched].sum()/effective)
        if apply:
            order=np.argsort(distances);cumulative=np.cumsum(weights[order])
            median=float(distances[order[min(len(order)-1,int(np.searchsorted(cumulative,effective/2)))]])
        else:median=raw['raw_median_m']
        retained=weights>1e-9
        ready=effective>=60 and ratio>=.65 and median<=.15
        raw.update(effective_points=effective,occlusion_weight_removed=excluded_weight,occlusion_budget_fraction=.40)
        if apply and candidate_fraction>.40:raw['occlusion_note']='疑似遮挡超过 40%，仅降低 40% 回波权重；其余仍计入评分，不突然切回全量评分' 
        reason=None
        if candidates.any() and not apply:
            raw['occlusion_note']='稳定结构支持不足，保留完整评分'
        if effective<60:reason='用于定位的有效回波不足 60 个'
        elif ratio<.65:reason='结构匹配 %.1f%%，低于 65%%（原始匹配 %.1f%%）'%(ratio*100,raw['raw_ratio']*100)
        elif median>.15:reason='结构贴合距离 %.1f cm，超过 15 cm'%(median*100)
        raw.update(ready=bool(ready),geometry_ready=bool(ready),ratio=ratio,median_m=median,
                   eligible_points=int(retained.sum()),excluded_points=int(n-retained.sum()),
                   occluded_fraction=float(excluded_weight/n),occlusion_applied=apply,reason=reason)
        return raw
