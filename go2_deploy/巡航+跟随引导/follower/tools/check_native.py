"""Read only. Exercise the same detection and tracking code on a synthetic frame."""
from pathlib import Path
import os, sys, subprocess, time, tempfile
from unittest.mock import patch
R=Path(__file__).resolve().parents[1]/'robot'
sys.path.insert(0,str(R))
import numpy as np
import cv2, torch, boxmot
import run_follow_trial, run_trajectory_observation
from opfollower.onboard import NativePerception,native_env
for f in (R/'native/infer',R/'native/rgbd_capture',R/'native/libopf_paper.so'):
    deps=subprocess.check_output(['ldd',str(f)],env=native_env(),text=True)
    if 'not found' in deps:
        raise RuntimeError(deps)
    for line in deps.splitlines():
        if ' => /home/' in line and str(R)+'/' not in line:
            raise RuntimeError('External development directory used: '+line)
    print('Linked:',f.name)
with tempfile.TemporaryDirectory() as tmp:
    real_popen=subprocess.Popen
    def private_lock(argv,*args,**kw):
        if argv[0] != str(R/'native/infer') or argv[-1]!='--rgbd':
            raise RuntimeError('unexpected child in synthetic test')
        argv=list(argv)
        argv[3]=str(Path(tmp)/'synthetic.lock')
        return real_popen(argv,*args,**kw)
    # Ensure BoxMOT is loaded before intercepting the native infer subprocess.
    from boxmot import BotSort,BotSortConfig
    with patch('subprocess.Popen',side_effect=private_lock):
        perception=NativePerception(R/'models',track_chairs=True)
    try:
        tracks,chairs,timing=perception.process(np.zeros((480,640,3),np.uint8),time.monotonic())
        libs=(Path('/proc')/str(perception.proc.pid)/'maps').read_text()
        if (R/'native/jetson/libnvinfer.so.8').is_file() and str(R/'native/jetson/libnvinfer.so.8') not in libs:
            raise RuntimeError('Private TensorRT library not loaded')
        print('YOLO26n / OSNet loaded, synthetic frame and BotSort OK',timing)
    finally:
        perception.close()

