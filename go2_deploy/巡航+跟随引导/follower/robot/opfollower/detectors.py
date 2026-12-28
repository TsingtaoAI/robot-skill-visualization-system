"""Lightweight detector catalog shared by UI, worker, and offline benchmarks."""
DEFAULT_DETECTOR='yolo26n'
DETECTORS={
    'yolo26n':dict(label='YOLO26n',weights='yolo26n.pt',family='yolo'),
    'yolo_world':dict(label='YOLO-World（论文基线）',weights='yolov8s-worldv2.pt',family='world'),
}

def detector_spec(name):
    if not isinstance(name,str) or name not in DETECTORS:
        raise ValueError('未知检测器；请选择 YOLO26n 或 YOLO-World')
    return DETECTORS[name].copy()
