"""One immutable enrolled gallery + conservative temporal appearance matching.

Per-frame detector IDs are never treated as identities. No automatic gallery updates.
Thresholds are initial experiment settings, not calibrated identity probabilities.
"""
import base64
import io
import math
from dataclasses import dataclass
from sec_common.guidance_policy import TARGET_MEMORY_SECONDS


def cosine(a, b):
    if len(a) != len(b) or not a or not all(math.isfinite(x) for x in (*a, *b)):
        raise ValueError('身份特征无效')
    norm = math.sqrt(sum(x*x for x in a) * sum(x*x for x in b))
    if norm < 1e-8:
        raise ValueError('身份特征为空')
    return max(-1., min(1., sum(x*y for x,y in zip(a,b))/norm))


def nearby(a, b):
    # Continuity only confirms consecutive observations; reacquisition starts fresh.
    ax, ay = (a[0]+a[2])/2, (a[1]+a[3])/2
    bx, by = (b[0]+b[2])/2, (b[1]+b[3])/2
    return math.hypot(ax-bx, ay-by) <= max(a[3]-a[1], b[3]-b[1]) * .6


@dataclass(frozen=True)
class MatchSettings:
    similarity: float = .80
    retain_similarity: float = .72
    margin: float = .08
    confirmations: int = 3
    max_gap: float = .75
    max_people: int = 6
    missing_memory: float = TARGET_MEMORY_SECONDS


class TargetMatcher:
    def __init__(self, settings=MatchSettings()):
        self.settings = settings
        self.reset()

    def reset(self):
        self.seen = False
        self._break()

    def _break(self):
        self.pending = None
        self.count = 0
        self.last_time = None
        self.missing = False

    def decide(self, candidates, gallery, now):
        scores = sorted([(max(cosine(c['feature'], g) for g in gallery), c)
                         for c in candidates], key=lambda x:x[0], reverse=True)
        public = [{'id': c['id'], 'similarity': round(score, 4)} for score,c in scores]
        result = dict(state='lost' if self.seen else 'searching', target_detection_id=None, scores=public,
                      similarity=None, confirmation_count=0)
        if not scores:
            gap = now-self.last_time if self.last_time is not None else float('inf')
            if (self.count >= self.settings.confirmations and self.pending is not None
                    and 0 < gap <= self.settings.missing_memory):
                self.missing = True
                result.update(tracking_state='temporarily_missing',
                              memory_remaining_ms=round((self.settings.missing_memory-gap)*1000))
            else:
                self._break()
            return result
        best, candidate = scores[0]
        result['similarity'] = round(best, 4)
        continuous = (self.pending is not None and self.last_time is not None
                      and 0 < now-self.last_time <= (self.settings.missing_memory if self.missing else self.settings.max_gap)
                      and nearby(candidate['box'], self.pending['box'])
                      and cosine(candidate['feature'], self.pending['feature']) >= self.settings.similarity)
        threshold = (self.settings.retain_similarity
                     if self.count >= self.settings.confirmations and continuous and not self.missing else self.settings.similarity)
        if best < threshold:
            self._break(); return result
        if len(scores) > 1 and best-scores[1][0] < self.settings.margin:
            self._break(); result['state']='ambiguous'; return result
        self.count = min(self.settings.confirmations, self.count+1) if continuous else 1
        self.pending, self.last_time = candidate, now
        self.missing = False
        result['confirmation_count'] = self.count
        result['state'] = 'matched' if self.count >= self.settings.confirmations else 'confirming'
        if result['state'] == 'matched':
            self.seen = True
            result['target_detection_id'] = candidate['id']
        return result


class AppearanceRecognizer:
    """Single worker owned pipeline; service epochs discard results across UI changes."""
    def __init__(self, embedder_factory):
        self.factory = embedder_factory
        self.embedder = None
        self.key = None
        self.gallery = []
        self.matcher = TargetMatcher()
        self.candidates = []

    def reset(self):
        self.matcher.reset()
        self.candidates = []

    def observe(self, frame, target, now):
        from PIL import Image
        self.candidates = []
        if not target or not target['views']:
            self.reset()
            return dict(state='unregistered', target_detection_id=None, scores=[])
        if self.embedder is None:
            self.embedder = self.factory()
        key = (target['id'], target['updated_at'])
        if key != self.key:
            samples = [Image.open(io.BytesIO(base64.b64decode(v['jpeg64']))).convert('RGB')
                       for v in target['views'].values()]
            self.gallery = self.embedder(samples)
            self.key = key; self.reset()
        if len(frame['detections']) > self.matcher.settings.max_people:
            self.reset()
            return dict(state='crowded', target_detection_id=None, scores=[])
        image = Image.open(io.BytesIO(frame['_jpeg'])).convert('RGB')
        eligible = [d for d in frame['detections'] if d['confidence'] >= .6
                    and d['box'][2]-d['box'][0] >= 32 and d['box'][3]-d['box'][1] >= 80]
        crops = [image.crop(tuple(d['box'])) for d in eligible]
        features = self.embedder(crops) if crops else []
        candidates = [dict(d, feature=f) for d,f in zip(eligible, features)]
        self.candidates = candidates
        return self.matcher.decide(candidates, self.gallery, now)
