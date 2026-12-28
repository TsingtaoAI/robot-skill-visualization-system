"""SSH stdin preview adapter to the robot-local Unix observer socket."""
import argparse
import json
import socket
import struct
import sys


def transact(path, body):
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as s:
        s.settimeout(20.);s.connect(path)
        s.sendall(json.dumps(body).encode()+b'\n')
        stream=s.makefile('rb')
        header=stream.read(8)
        if len(header)!=8:raise RuntimeError('observer response missing')
        a,b=struct.unpack('<II',header)
        if a>131072 or b>1000000:raise ValueError('observer response too large')
        raw,jpeg=stream.read(a),stream.read(b)
        if len(raw)!=a or len(jpeg)!=b:raise RuntimeError('observer response truncated')
        meta=json.loads(raw)
        if meta.get('error'):raise RuntimeError(meta['error'])
        return meta,jpeg


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--socket',required=True);args=ap.parse_args()
    session=transact(args.socket,dict(action='start'))[0]['session']
    previous=-1
    # EOF releases only this preview connection. The onboard task/camera owner
    # continues independently. Explicit release is bound to this exact session.
    for line in sys.stdin:
        body=json.loads(line)
        if body.get('action')=='stop':
            transact(args.socket,dict(action='stop',session=session));break
        meta,jpeg=transact(args.socket,dict(action='frame',session=session,after=previous,
                                          approval=body.get('approval')))
        previous=meta['source_frame']
        raw=json.dumps(meta,allow_nan=False).encode()
        sys.stdout.buffer.write(struct.pack('<II',len(raw),len(jpeg))+raw+jpeg)
        sys.stdout.buffer.flush()


if __name__=='__main__':main()
