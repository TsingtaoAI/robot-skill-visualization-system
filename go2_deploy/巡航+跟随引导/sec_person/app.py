"""Optional observation service; same project, independent lifecycle and port."""
import argparse
import json
import os
import signal
from http.server import ThreadingHTTPServer
from pathlib import Path
from sec_common.config import load_config
from .http import make_handler
from .service import PersonService
from .transport import CameraTransport
from .identity import AppearanceRecognizer
from .reid import OnnxEmbedding
from .front_transport import FrontCameraTransport
from sec_follow.destinations import Destinations
from sec_follow.turn_transport import TurnTransport


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--port', type=int, default=8910)
    parser.add_argument('--serial', required=True)
    parser.add_argument('--depth-worker-local', action='store_true',
                        help='Run depth worker directly when this service is installed onboard')
    parser.add_argument('--depth-runtime', default='/home/unitree/nav_thesis_sec/person_runtime')
    parser.add_argument('--reid-model', type=Path, default=Path(__file__).resolve().parents[1] / '_person_runtime/osnet_x0_25_msmt17.onnx')
    args = parser.parse_args()
    os.umask(0o077)
    config_path = Path(args.config).resolve()
    config = load_config(config_path, 'console')
    data = (config_path.parent / config.get('data_dir', 'data')).resolve()
    token = json.loads((data / 'access_token.json').read_text())['token']
    # Host is read when explicitly starting, so a workstation connection change is respected.
    def factory():
        if args.depth_worker_local:
            return CameraTransport(None, args.depth_runtime, args.serial, local=True)
        host = load_config(config_path, 'console')['robot']['ssh_host']
        return CameraTransport(host, args.depth_runtime, args.serial, onboard=True)
    def front_factory():
        host = load_config(config_path, 'console')['robot']['ssh_host']
        return FrontCameraTransport(host, '/home/unitree/nav_thesis_sec/person_runtime', token)
    recognizer_factory = (lambda: AppearanceRecognizer(lambda: OnnxEmbedding(args.reid_model))) if args.reid_model.is_file() else None
    service = PersonService(factory, data / 'person_enrollment', recognizer_factory=recognizer_factory,
                            front_factory=front_factory, destinations=Destinations(token),
                            turn_factory=lambda: TurnTransport(load_config(config_path, 'console')['robot']['ssh_host'], token))
    from sec_follow.reception import Reception
    service.reception = Reception(data / "person_enrollment/reception.json", service.destinations, token)
    from sec_follow.guidance import Guidance, Console
    service.guidance = Guidance(service, Console(token))
    from sec_follow.reception_task import ReceptionTask
    service.reception_task = ReceptionTask(service, service.guidance, Console(token))
    server = ThreadingHTTPServer((config.get('bind', '0.0.0.0'), args.port), make_handler(service, token))
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        print('SEC_PERSON_READY', args.port, flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        service.reception_task.close(); service.guidance.close(); service.stop(); server.server_close()


if __name__ == '__main__':
    main()
