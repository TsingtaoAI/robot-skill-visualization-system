"""Optional asynchronous monocular estimates. Never fills trusted metric depth."""
import math
from pathlib import Path
import struct
import subprocess
import threading
import time
import numpy as np
from .onboard import native_env,read_exact,close_process

def torso_estimate(depth,box,content_box):
    """Map a detector torso ROI through the crop/stretch into the depth grid."""
    cx1,cy1,cx2,cy2=map(float,content_box)
    x1,y1,x2,y2=map(float,box)
    if not all(math.isfinite(x) for x in (*box,*content_box)) or x2<=x1 or y2<=y1 or cx2<=cx1 or cy2<=cy1:
        return None
    h,w=depth.shape
    xa=max(cx1,x1+.3*(x2-x1));xb=min(cx2,x1+.7*(x2-x1))
    ya=max(cy1,y1+.25*(y2-y1));yb=min(cy2,y1+.65*(y2-y1))
    if xa>=xb or ya>=yb:return None
    ix1=max(0,int((xa-cx1)/(cx2-cx1)*(w-1)));ix2=min(w,int((xb-cx1)/(cx2-cx1)*(w-1))+1)
    iy1=max(0,int((ya-cy1)/(cy2-cy1)*(h-1)));iy2=min(h,int((yb-cy1)/(cy2-cy1)*(h-1))+1)
    values=depth[iy1:iy2,ix1:ix2]
    values=values[np.isfinite(values)&(values>0)]
    if values.size<16:return None
    q25,median,q75=np.percentile(values,[25,50,75])
    return dict(estimated_depth_m=float(median),roi_iqr_m=float(q75-q25),pixels=int(values.size))

class NativeDepth:
    def __init__(self,models):
        root=Path(models).parent;self.proc=None;self.ready=False
        try:
            self.proc=subprocess.Popen([str(root/'native/depth'),str(Path(models)/'yolo26n_depth768_fp16.engine')],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,bufsize=0,env=native_env())
        except Exception:self.close();raise

    def wait_ready(self):
        if not self.ready:
            if read_exact(self.proc.stdout,4,45)!=b'D768':raise ValueError('Depth engine handshake failed')
            self.ready=True

    def predict(self,image):
        self.wait_ready()
        h,w=image.shape[:2];payload=memoryview(struct.pack('<II',w,h)+np.ascontiguousarray(image).tobytes())
        while payload:
            n=self.proc.stdin.write(payload)
            if not n:raise EOFError('Depth input closed')
            payload=payload[n:]
        return np.frombuffer(read_exact(self.proc.stdout,768*768*4,5),dtype='<f4').reshape(768,768)

    def close(self):close_process(self.proc);self.proc=None

class AsyncMonocularRange:
    def __init__(self,models,hz=3.,factory=NativeDepth):
        self.models=models;self.factory=factory;self.period=1/hz
        self.cv=threading.Condition();self.pending=None;self.latest=None;self.closed=False
        self.last_submit=-math.inf;self.state='waiting_target';self.error=None;self.native=None
        self.thread=threading.Thread(target=self._run,name='monocular-depth',daemon=True);self.thread.start()

    def submit(self,image,box,content_box,target_id,epoch,capture):
        now=time.monotonic()
        with self.cv:
            if self.closed or now-self.last_submit<self.period:return
            self.last_submit=now
            x1,y1,x2,y2=map(int,content_box)
            self.pending=dict(image=np.ascontiguousarray(image[y1:y2,x1:x2]).copy(),box=list(box),
                content_box=list(content_box),target_id=target_id,epoch=epoch,capture_monotonic=capture)
            self.cv.notify()

    def _run(self):
        try:
            while True:
                with self.cv:
                    while self.pending is None and not self.closed:self.cv.wait()
                    if self.closed:return
                if self.native is None:
                    self.state='loading';self.native=self.factory(self.models)
                    if hasattr(self.native,'wait_ready'):self.native.wait_ready()
                with self.cv:
                    if self.closed:return
                    job=self.pending;self.pending=None
                if job is None:continue
                began=time.monotonic();depth=self.native.predict(job['image'])
                result=torso_estimate(depth,job['box'],job['content_box'])
                with self.cv:
                    self.latest=None if result is None else dict(result,target_id=job['target_id'],epoch=job['epoch'],
                        capture_monotonic=job['capture_monotonic'],inference_ms=(time.monotonic()-began)*1000)
                    self.state='ready' if result else 'invalid'
        except Exception as exc:
            with self.cv:self.error=type(exc).__name__+': '+str(exc)[:180];self.state='error';self.latest=None
        finally:
            if self.native:self.native.close()

    def measurement(self,target_id,epoch,now):
        with self.cv:
            value=self.latest
            if value is None or value['target_id']!=target_id or value['epoch']!=epoch:return None
            age=now-value['capture_monotonic']
            if not 0<=age<=.6:return None
            return dict(value,age_s=age,kind='monocular_estimate',camera_calibrated=False,control_eligible=False)

    def close(self):
        with self.cv:self.closed=True;self.pending=None;self.cv.notify_all()
        self.thread.join(timeout=6)
        if self.thread.is_alive() and self.native:
            self.native.close();self.thread.join(timeout=2)
