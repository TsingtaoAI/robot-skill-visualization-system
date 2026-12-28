"""Jetson adapters. GPU inference uses native TensorRT; tracking stays local CPU.

Python/torch is isolated from JetPack. No ROS, motion SDK or remote inference.
"""
import json
import math
import os
from pathlib import Path
import select
import struct
import subprocess
import time

def native_env():
    env=os.environ.copy()
    for name in ('PYTHONPATH','PYTHONHOME','LD_PRELOAD','LD_LIBRARY_PATH',
                 'QT_QPA_PLATFORM_PLUGIN_PATH','QT_QPA_FONTDIR'):
        env.pop(name,None)
    env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    root=Path(__file__).resolve().parents[1]
    env['LD_LIBRARY_PATH']=':'.join(str(root/p) for p in ('libs','native/jetson','vendor/acados/lib'))
    return env

def read_exact(pipe,n,timeout=5.):
    result=bytearray();deadline=time.monotonic()+timeout
    while len(result)<n:
        left=deadline-time.monotonic()
        if left<=0 or not select.select([pipe],[],[],left)[0]:raise TimeoutError('Local camera/inference timeout')
        part=os.read(pipe.fileno(),n-len(result))
        if not part:raise EOFError('Local camera/inference exited')
        result.extend(part)
    return bytes(result)

def close_process(proc):
    if proc is None:return
    if proc.poll() is None:
        proc.terminate()
        try:proc.wait(timeout=4)
        except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=3)
    for stream in (proc.stdin,proc.stdout):
        if stream:stream.close()

def letterbox(image):
    import cv2
    import numpy as np
    h,w=image.shape[:2];scale=min(640/w,480/h)
    rw,rh=round(w*scale),round(h*scale)
    out=np.full((480,640,3),114,dtype=np.uint8)
    x,y=(640-rw)//2,(480-rh)//2
    out[y:y+rh,x:x+rw]=cv2.resize(image,(rw,rh),interpolation=cv2.INTER_AREA)
    return out

class NativeCameraSource:
    def __init__(self,backend=None):
        self.proc=None;self.sequence=-1;self.request_id=0
        self.path=Path('/home/unitree/nav_thesis_sec/slam2d_ws/sec_camera/capture.py')
        if backend is None:
            config=Path(__file__).resolve().parent.parent/'config/front_camera.json'
            backend=json.loads(config.read_text()).get('backend') if config.exists() else 'sdk_snapshot'
        if backend not in ('sdk_snapshot','unitree_udp'):raise ValueError('Invalid front camera backend')
        self.backend=backend

    def read(self):
        import cv2
        import numpy as np
        if self.proc is None:
            self.proc=subprocess.Popen(['/usr/bin/python3','-B','-u',str(self.path),'--pull-preview','--backend',self.backend],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=native_env(),bufsize=0)
            self.sequence=-1
        try:
            self.request_id+=1;began=time.monotonic()
            request=dict(request_id=self.request_id,after=self.sequence,width=640,quality=75)
            self.proc.stdin.write((json.dumps(request)+'\n').encode())
            a,b=struct.unpack('<II',read_exact(self.proc.stdout,8))
            if not 0<a<32768 or not 0<=b<=2_000_000:raise ValueError('Invalid local camera payload')
            meta=json.loads(read_exact(self.proc.stdout,a));raw=read_exact(self.proc.stdout,b)
            received=time.monotonic()
            if meta.get('request_id')!=self.request_id or meta.get('protocol')!=2:raise ValueError('Camera protocol mismatch')
            if not raw:return None
            age=float(meta['source_age_s']);wait=float(meta['response_time_s']);seq=int(meta['sequence'])
            if not all(math.isfinite(x) and x>=0 for x in (age,wait)) or seq<=self.sequence:
                raise ValueError('Invalid camera age/sequence')
            image=cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_COLOR)
            if image is None:raise ValueError('Invalid local JPEG')
            self.sequence=seq
            h,w=image.shape[:2];scale=min(640/w,480/h);rw,rh=round(w*scale),round(h*scale)
            left,top=(640-rw)//2,(480-rh)//2
            return dict(image=letterbox(image),source_sequence=seq,
                capture_monotonic=received-age-max(0.,received-began-wait),received_monotonic=received,
                depth=None,intrinsics=None,source='go2_front_onboard',age_origin=meta.get('age_origin','sdk_receipt'),camera_backend=self.backend,
                content_box=[left,top,left+rw,top+rh])
        except (OSError,EOFError,ValueError,KeyError):
            self.close();raise OSError('Local camera unavailable; reconnecting')

    def close(self):
        close_process(self.proc);self.proc=None

def make_detections(rows):
    import numpy as np
    import torch
    from boxmot.structures import Boxes,Detections
    boxes=np.asarray([r['box'] for r in rows],dtype=np.float32).reshape(-1,4)
    features=np.asarray([r['embedding'] for r in rows],dtype=np.float32).reshape(-1,512)
    return Detections(geometry=Boxes(torch.from_numpy(boxes)),
        scores=torch.tensor([r['confidence'] for r in rows],dtype=torch.float32),
        class_ids=torch.tensor([r.get('class_id',0) for r in rows],dtype=torch.int64),embeddings=torch.from_numpy(features))

def tracking_config(tracking_hz=20.):
    from boxmot import BotSortConfig
    # .2-.4 detections sustain active tracks in the low-confidence pass.
    # They never create tracks. Preserve high-pass recovery and .5 births.
    return BotSortConfig(max_lost_frames=max(20, round(2*tracking_hz)), use_embeddings=True,
                         det_thresh=.2,track_low_thresh=.2,track_high_thresh=.4,new_track_thresh=.5)


class NativePerception:
    def __init__(self,models,tracking_hz=10.,world_engine=None,track_chairs=False):
        import cv2
        import torch
        from boxmot import BotSort,BotSortConfig
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        # Preserve the original nominal two-second buffer as update rate rises.
        self.world = world_engine is not None
        self.world_onnx = None
        self.tracker=BotSort(config=(BotSortConfig(max_lost_frames=20,use_embeddings=True) if self.world
                                     else tracking_config(tracking_hz)),per_class=self.world or track_chairs)
        models=Path(models);root=models.parent;self.proc=None;self.features={}
        try:
            executable = root/('native/infer_world' if self.world else 'native/infer')
            engine = Path(world_engine) if self.world else models/'yolo26n_fp16.engine'
            command = [str(executable),str(engine),str(models/'osnet_fp16.engine'),
                       '/home/unitree/nav_thesis_sec/person_runtime/front_inference.lock']
            if self.world:
                if engine.suffix == '.onnx':
                    self.world_onnx = OnnxWorldDetector(root,engine)
                    command.append('--external-world')
                else:
                    command.append('--world')
            elif track_chairs:
                command.append('--rgbd')
            self.proc=subprocess.Popen(command,
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=native_env(),bufsize=0)
            if self._reply(timeout=45).get('ready') is not True:raise ValueError('Native inference not ready')
        except Exception:self.close();raise

    def _reply(self,timeout=5):
        size=struct.unpack('<I',read_exact(self.proc.stdout,4,timeout))[0]
        if not 0<size<1_000_000:raise ValueError('Invalid inference payload')
        return json.loads(read_exact(self.proc.stdout,size,timeout))

    def process(self,image,stamp):
        import numpy as np
        if image.shape!=(480,640,3):raise ValueError('Native inference requires letterbox 640x480')
        raw=np.ascontiguousarray(image).tobytes();payload=struct.pack('<I',len(raw))+raw
        detector_ms = None
        detector = getattr(self,'world_onnx',None)
        if detector is not None:
            started = time.perf_counter()
            boxes = detector.detect(image)
            detector_ms = (time.perf_counter()-started)*1000
            payload += struct.pack('<I',len(boxes)) + boxes.astype('<f4').tobytes()
        view=memoryview(payload)
        while view:
            n=self.proc.stdin.write(view)
            if not n:raise EOFError('Inference input closed')
            view=view[n:]
        meta=self._reply();began=time.perf_counter()
        result=self.tracker.update(make_detections(meta['detections']),image,timestamp_s=stamp)
        tracked=result.to_aabb_rows().numpy();tracks=[];obstacles=[];self.features={}
        for x1,y1,x2,y2,tid,confidence,cls,index in tracked:
            idx=int(index)
            if 0<=idx<len(meta['detections']):self.features[int(tid)]=meta['detections'][idx]['embedding']
            track = dict(id=int(tid),box=[float(x1),float(y1),float(x2),float(y2)],
                confidence=float(confidence),observed=int(index)>=0,u_px=float((x1+x2)/2),optical_depth_m=None)
            if int(cls)==1:
                obstacles.append(dict(track,label='chair'))
            else:
                tracks.append(track)
        return tracks,obstacles,dict(detector_ms=meta['detector_ms'] if detector_ms is None else detector_ms,reid_ms=meta['reid_ms'],
            detection_count=len(meta['detections']),
            low_confidence_count=sum(d['confidence']<.4 for d in meta['detections']),
            tracker_ms=(time.perf_counter()-began)*1000,
            inference_location='onboard_onnx' if detector is not None else 'onboard_tensorrt')

    def close(self):
        close_process(self.proc);self.proc=None


class OnnxWorldDetector:
    def __init__(self,root,model):
        import sys
        sys.path.insert(0,str(root/'vendor/onnxruntime_paper'))
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        options.add_session_config_entry('session.intra_op.allow_spinning','0')
        self.session = ort.InferenceSession(str(model),options,providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name

    def detect(self,image):
        import cv2
        import numpy as np
        rgb = np.ascontiguousarray(image[:,:,::-1].transpose(2,0,1)[None],dtype=np.float32)/255.
        output = self.session.run(None,{self.input_name:rgb})[0][0].T
        labels = output[:,4:].argmax(axis=1)
        scores = output[np.arange(len(output)),4+labels]
        rows = []
        for label in (0,1):
            keep = (labels==label)&(scores>=.4)
            xywh = output[keep,:4].copy()
            xywh[:,:2] -= xywh[:,2:]/2
            confidence = scores[keep]
            for index in cv2.dnn.NMSBoxes(xywh.tolist(),confidence.tolist(),.4,.7):
                x,y,w,h = xywh[index]
                left,top,right,bottom = np.clip([x,y,x+w,y+h],0,[640,480,640,480]).astype(int)
                if right>left and bottom>top:
                    rows.append([left,top,right,bottom,confidence[index],label])
        rows.sort(key=lambda row: row[4],reverse=True)
        return np.asarray(rows[:300],dtype=np.float32).reshape(-1,6)
