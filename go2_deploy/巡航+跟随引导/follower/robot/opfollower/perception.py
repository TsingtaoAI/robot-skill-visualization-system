"""Interchangeable YOLO detector + unchanged BoxMOT BoTSORT / OSNet tracking."""
import time
from pathlib import Path
import numpy as np
from .detectors import DEFAULT_DETECTOR,detector_spec


class PaperPerception:
    def __init__(self,models,device='cuda:0',detector=DEFAULT_DETECTOR):
        spec=detector_spec(detector)
        from ultralytics import YOLO,YOLOWorld
        from boxmot import BotSort,BotSortConfig,ReIDConfig
        self.device=device;self.detector_name=detector
        models=Path(models).resolve();models.mkdir(parents=True,exist_ok=True)
        factory=YOLOWorld if spec['family']=='world' else YOLO
        self.detector=factory(str(models/spec['weights']))
        # Pretrained COCO embeddings already include person/chair; avoids a live
        # text encoder in the per-frame path. Additional prompts are a later experiment.
        self.names=self.detector.names
        self.person_class=next(i for i,n in self.names.items() if n=='person')
        self.classes=[i for i,n in self.names.items() if n in ('person','chair')]
        self.tracker=BotSort(config=BotSortConfig(max_lost_frames=20,use_embeddings=True),
                            reid=ReIDConfig(model=models/'osnet_x0_25_msmt17.pt',device=device,
                                            precision='fp16' if device!='cpu' else 'fp32',batch_size=16,
                                            allow_download=False))
        self.detector.predict(np.zeros((480,640,3),dtype=np.uint8),device=device,imgsz=(480,640),
                              conf=.4,classes=self.classes,verbose=False)
        # Trigger the public lazy ReID path during loading, then discard the
        # synthetic warmup track. It must never become a selectable identity.
        self.tracker.update(np.array([[100.,100.,200.,350.,.95,float(self.person_class)]]),
                            np.zeros((480,640,3),dtype=np.uint8),timestamp_s=0.)
        self.tracker.reset()

    def process(self,image,stamp):
        began=time.perf_counter()
        result=self.detector.predict(image,device=self.device,imgsz=(480,640),conf=.4,
                                     classes=self.classes,verbose=False)[0]
        det_ms=(time.perf_counter()-began)*1000
        boxes=result.boxes
        rows=np.column_stack((boxes.xyxy.cpu().numpy(),boxes.conf.cpu().numpy(),boxes.cls.cpu().numpy()))
        people=rows[rows[:,5]==self.person_class]
        start=time.perf_counter()
        tracked=self.tracker.update(people,image,timestamp_s=stamp)
        tracking_ms=(time.perf_counter()-start)*1000
        tracks=[]
        for row in tracked:
            x1,y1,x2,y2,tid,confidence,cls,index=row
            tracks.append(dict(id=int(tid),box=[float(x1),float(y1),float(x2),float(y2)],
                confidence=float(confidence),observed=int(index)>=0,u_px=float((x1+x2)/2),
                optical_depth_m=None))
        obstacles=[dict(label=self.names[int(row[5])],box=row[:4].astype(float).tolist(),confidence=float(row[4]))
                   for row in rows if int(row[5])!=self.person_class]
        return tracks,obstacles,dict(detector_ms=det_ms,tracker_ms=tracking_ms)
