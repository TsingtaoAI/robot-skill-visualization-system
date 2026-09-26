# YOLO-World weights

Place here:
- yolov8x-worldv2.pt (preferred)
- yolov8s-worldv2.pt (lighter)

```bash
cd "$(dirname "$0")"
curl -L -o yolov8s-worldv2.pt \
  https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-worldv2.pt
curl -L -o yolov8x-worldv2.pt \
  https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8x-worldv2.pt
```

No dependency on the LOVON repo at runtime.
