"""Optional local appearance embedding adapter. No camera or motion dependency."""
import hashlib
from pathlib import Path

MODEL_SHA256 = '44dc1d72545126b942e39c43e4788f794f4e4c1e9c0e26d63c41a85d451cdec2'


class OnnxEmbedding:
    def __init__(self, model, sha256=MODEL_SHA256):
        # Loading happens on explicit recognition, never while importing the module.
        import onnxruntime as ort
        model = Path(model)
        if hashlib.sha256(model.read_bytes()).hexdigest() != sha256:
            raise ValueError('ReID 模型校验失败')
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(str(model), options, providers=['CPUExecutionProvider'])
        if self.session.get_inputs()[0].shape[1:] != [3, 256, 128]:
            raise ValueError('ReID 模型输入规格错误')

    def __call__(self, images):
        import numpy as np
        from PIL import Image
        if not 1 <= len(images) <= 6:
            raise ValueError('ReID 批量超限')
        batch = np.stack([np.asarray(im.convert('RGB').resize((128, 256), Image.Resampling.BILINEAR),
                                     dtype=np.float32).transpose(2, 0, 1) for im in images]) / 255
        batch = (batch - np.array([.485, .456, .406], np.float32)[None, :, None, None]) / np.array(
            [.229, .224, .225], np.float32)[None, :, None, None]
        output = self.session.run(None, {'images': batch})[0]
        norms = np.linalg.norm(output, axis=1, keepdims=True)
        if output.shape != (len(images), 512) or not np.isfinite(output).all() or (norms < 1e-8).any():
            raise ValueError('ReID 特征无效')
        return (output / norms).tolist()
