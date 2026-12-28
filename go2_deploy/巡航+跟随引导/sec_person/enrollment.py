"""One explicitly selected target, up to three manual views; no identity claims."""
import io
import base64
import json
import os
import time
import uuid
from pathlib import Path

VIEWS = ('front', 'side', 'back')


class Enrollment:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = self.root / 'target.json'
        self.target = json.loads(path.read_text()) if path.exists() else None

    def summary(self):
        if not self.target:
            return None
        result = {k: self.target[k] for k in ('id', 'label', 'updated_at')}
        result['views'] = {v: {k: x for k, x in info.items() if k != 'jpeg64'}
                           for v, info in self.target['views'].items()}
        return result

    def sample(self, view):
        if view not in VIEWS or not self.target or view not in self.target['views']:
            return None
        return base64.b64decode(self.target['views'][view]['jpeg64'], validate=True)

    def save(self, frame, detection_id, view, label):
        from PIL import Image
        if view not in VIEWS or not isinstance(label, str) or not 1 <= len(label.strip()) <= 40:
            raise ValueError('请选择视角并填写 1–40 字的目标名称')
        if type(detection_id) is not int:
            raise ValueError('人物编号无效')
        d = next((d for d in frame['detections'] if d['id'] == detection_id), None)
        if d is None:
            raise ValueError('该画面中没有这个人物')
        image = Image.open(io.BytesIO(frame['_jpeg']))
        crop = image.crop(tuple(d['box']))
        if crop.width < 32 or crop.height < 80:
            raise ValueError('人物太小，请靠近一些再登记')
        target = dict(self.target or dict(id=uuid.uuid4().hex, views={}))
        target['views'] = dict(target['views'])
        target.update(label=label.strip(), updated_at=time.time())
        encoded = io.BytesIO(); crop.save(encoded, format='JPEG', quality=90)
        target['views'][view] = dict(frame_id=frame['frame_id'], box=d['box'],
                                    confidence=d['confidence'], saved_at=time.time(),
                                    jpeg64=base64.b64encode(encoded.getvalue()).decode('ascii'))
        # Image and metadata commit together, so disk failure cannot mix versions.
        tmp = self.root / 'target.tmp'
        tmp.write_text(json.dumps(target, ensure_ascii=False), encoding='utf-8')
        os.chmod(tmp, 0o600)
        os.replace(tmp, self.root / 'target.json')
        self.target = target
        return self.summary()

    def clear(self):
        for name in ('target.json', 'target.tmp'):
            (self.root / name).unlink(missing_ok=True)
        self.target = None
