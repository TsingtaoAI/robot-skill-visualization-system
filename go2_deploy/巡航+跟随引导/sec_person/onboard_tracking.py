"""Robot-local identity continuity and range evidence. No motion interfaces."""
import copy
import math
import uuid
from .identity_assist import associate
from sec_common.guidance_policy import OBSERVATION_SECONDS, TARGET_MEMORY_SECONDS


def cosine(a, b):
    if not a or not b or len(a) != len(b):return -1.
    norm = math.sqrt(sum(x*x for x in a)*sum(x*x for x in b))
    return sum(x*y for x, y in zip(a, b))/norm if norm > 1e-8 else -1.


class OnboardTracker:
    def __init__(self, session=None):
        self.session = session or uuid.uuid4().hex
        self.tracks = {}
        self.approved = None
        self.target_key = None
        self.anchor = None
        self.until = 0.
        self.distance = None
        self.sequence = -1
        self.reason = '等待身份确认'

    def approve(self, session, token, target_key, now):
        track = self.tracks.get(token)
        if (session != self.session or not track or now-track['seen'] > .5
                or not isinstance(target_key, list) or len(target_key) != 2
                or not isinstance(target_key[0], str)):
            return False
        self.approved, self.target_key = token, list(target_key)
        self.anchor = list(track['d'].get('embedding') or [])
        self.until = 0.  # Approval itself never manufactures a fresh range.
        return True

    def revoke(self, keep_binding=False):
        self.approved = self.anchor = None
        if not keep_binding:self.target_key = None
        self.until = 0.

    def update(self, detections, sequence, acquired, now):
        if sequence <= self.sequence:
            raise ValueError('机载相机帧没有前进')
        self.sequence = sequence
        boxes = copy.deepcopy(detections)
        remaining = list(boxes)
        # The confirmed target gets first association, but an ambiguous pair
        # cannot be resolved merely by list order.
        keys = sorted(self.tracks, key=lambda k: k != self.approved)
        for key in keys:
            t = self.tracks[key]
            if now-t['seen'] > TARGET_MEMORY_SECONDS:
                del self.tracks[key]
                # Losing a visual track revokes motion, not the task's guest.
                # Explicit stop/camera shutdown still clears the binding.
                if key == self.approved:self.revoke(keep_binding=True)
                continue
            matched = associate(t['d'], remaining)
            # Strong appearance disagreement rejects a geometric ID switch.
            # Missing features do not interrupt an otherwise continuous track.
            if (key==self.approved and matched is not None and self.anchor
                    and matched.get('embedding') and cosine(self.anchor,matched['embedding'])<.5):
                matched=None
            if matched is None and key == self.approved and self.anchor:
                scores = sorted([(cosine(self.anchor, d.get('embedding')), i, d)
                                 for i, d in enumerate(remaining)], reverse=True, key=lambda x:x[0])
                if scores and scores[0][0] >= .80 and (len(scores) == 1 or scores[0][0]-scores[1][0] >= .10):
                    matched = scores[0][2]
            if matched is not None:
                matched['track_token'] = key
                t.update(d=copy.deepcopy(matched), seen=now)
                remaining.remove(matched)
        for d in remaining:
            key = uuid.uuid4().hex
            d['track_token'] = key
            self.tracks[key] = dict(d=copy.deepcopy(d), seen=now)
        selected = next((d for d in boxes if d.get('track_token') == self.approved), None)
        self.reason = '短暂漏检，保留身份；仅沿用上一观测剩余时间'
        if self.approved is None:
            self.until = 0.; self.reason = '等待身份确认'
        elif selected is not None:
            depth, bearing = selected.get('distance_m'), selected.get('bearing_deg')
            valid = (type(depth) in (float, int) and math.isfinite(depth)
                     and type(bearing) in (float, int) and math.isfinite(bearing) and abs(bearing) <= 50.)
            distance = depth/math.cos(math.radians(bearing)) if valid else None
            quality = selected.get('depth_quality') or {}
            if valid and .8 <= distance <= 4.:
                self.distance = distance
                self.until = acquired+OBSERVATION_SECONDS
                self.reason = '机载目标与距离有效'
            elif (not valid and depth is None and type(bearing) in (int,float)
                  and math.isfinite(bearing) and abs(bearing) <= 50.
                  and quality.get('reason') in ('mixed_depth', 'insufficient_depth')
                  and self.distance is not None and 1.2 <= self.distance <= 3.):
                self.reason = '短暂测距缺口；仅沿用上一观测剩余时间'
            else:
                self.until = 0.; self.distance = distance
                self.reason = '目标距离或视角超出引导范围'
        return boxes, self.evidence(now)

    def evidence(self, now):
        return dict(schema=1, session=self.session, approved_track=self.approved,
                    target_key=self.target_key, updated=now, source_frame=self.sequence,
                    valid_until=self.until if self.approved else 0.,
                    allowed=bool(self.approved and 0 < self.until-now <= OBSERVATION_SECONDS),
                    distance_m=self.distance, reason=self.reason)
