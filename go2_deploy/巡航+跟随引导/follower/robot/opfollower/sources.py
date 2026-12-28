"""Observation-only sources. No navigation, SDK or person-service endpoints."""
import json
import math
import time
import urllib.request
from pathlib import Path


class FrontCameraSource:
    def __init__(self,url,token_file):
        self.url=url.rstrip('/');self.token=json.loads(Path(token_file).read_text())['token']
        self.sequence=-1;self.closed=False

    def read(self):
        import cv2
        import numpy as np
        began=time.monotonic()
        request=urllib.request.Request(self.url+'/frame?after='+str(self.sequence),headers={'X-SEC-Token':self.token})
        with urllib.request.urlopen(request,timeout=3) as response:
            if response.status==204:return None
            length=int(response.headers['Content-Length'])
            if not 100<=length<=2_000_000:raise ValueError('Invalid camera frame size')
            raw=response.read(length)
            if len(raw)!=length:raise ValueError('Incomplete camera frame')
            seq=int(response.headers['X-SEC-Frame-Id'])
            age=float(response.headers['X-SEC-Frame-Age-Ms'])/1000
            wait=float(response.headers['X-SEC-Frame-Wait-Ms'])/1000
        received=time.monotonic();rtt=received-began
        if not all(math.isfinite(v) and v>=0 for v in (age,wait)) or wait>rtt+.05:
            raise ValueError('Invalid source timing')
        if seq<=self.sequence:
            self.sequence=-1
            raise ValueError('Camera stream restarted or frame was repeated')
        self.sequence=seq
        image=cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_COLOR)
        if image is None:raise ValueError('Invalid camera JPEG')
        # Conservative local capture bound, never turn receipt into a new capture.
        capture=received-age-max(0.,rtt-wait)
        return dict(image=image,source_sequence=seq,capture_monotonic=capture,
                    received_monotonic=received,depth=None,intrinsics=None,source='go2_front_rgb')

    def close(self):
        self.closed=True  # Shared on-demand capture idles itself; never stop another owner.


class VideoSource:
    def __init__(self,path):
        import cv2
        self.cap=cv2.VideoCapture(str(path));self.sequence=0
        if not self.cap.isOpened():raise ValueError('Cannot open input video')

    def read(self):
        ok,image=self.cap.read()
        if not ok:raise EOFError('Video completed')
        self.sequence+=1;t=time.monotonic()
        return dict(image=image,source_sequence=self.sequence,capture_monotonic=t,
                    received_monotonic=t,depth=None,intrinsics=None,source='video_rgb')

    def close(self):self.cap.release()


class DemoSource:
    """Looping synthetic occlusion of a public still image, not a robot recording."""
    def __init__(self,path):
        import cv2
        import numpy as np
        src=cv2.imread(str(path))
        if src is None:raise ValueError('Offline sample is missing')
        height=360;width=round(src.shape[1]*height/src.shape[0])
        self.image=np.full((360,640,3),25,dtype=np.uint8)
        self.offset=(640-width)//2
        self.image[:,self.offset:self.offset+width]=cv2.resize(src,(width,height))
        self.sequence=0

    def read(self):
        import cv2
        self.sequence+=1;phase=((self.sequence-1)%240)/10.
        image=self.image.copy()
        # Hide the left-of-centre person for 1.2 seconds, preserving other people.
        if 10.<=phase<11.2:
            cv2.rectangle(image,(self.offset+15,130),(self.offset+86,305),(25,25,25),-1)
        cv2.putText(image,'SYNTHETIC STILL-IMAGE REPLAY  '+format(phase,'.1f')+'s',
                    (12,24),cv2.FONT_HERSHEY_SIMPLEX,.48,(210,210,210),1)
        stamp=time.monotonic()
        return dict(image=image,source_sequence=self.sequence,capture_monotonic=stamp,
                    received_monotonic=stamp,depth=None,intrinsics=None,source='synthetic_demo')

    def close(self):pass
