"""Authenticated encrypted latest-frame datagrams, independent of motion control."""
import os,struct
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
AAD=b'go2-trajectory-preview-v1'
CHUNK=1000
MAX_BYTES=256000

class Codec:
    def __init__(self,key):self.cipher=AESGCM(key)
    def seal(self,data):
        nonce=os.urandom(12);return nonce+self.cipher.encrypt(nonce,data,AAD)
    def open(self,data):
        if not 29<=len(data)<=1200:raise ValueError('Invalid packet length')
        return self.cipher.decrypt(data[:12],data[12:],AAD)
    def request(self,rid):
        if len(rid)!=12:raise ValueError('Invalid request id')
        return self.seal(b'Q'+rid)
    def fragments(self,rid,data):
        if not 0<len(data)<=MAX_BYTES:raise ValueError('Frame too large')
        count=(len(data)+CHUNK-1)//CHUNK
        return [self.seal(b'F'+rid+struct.pack('<HHI',i,count,len(data))+data[i*CHUNK:(i+1)*CHUNK]) for i in range(count)]

class Assembly:
    def __init__(self,codec,rid):self.codec=codec;self.rid=rid;self.parts={};self.layout=None
    def accept(self,packet):
        raw=self.codec.open(packet)
        if len(raw)<22 or raw[:1]!=b'F' or raw[1:13]!=self.rid:return None
        index,count,size=struct.unpack('<HHI',raw[13:21]);part=raw[21:]
        if not 0<size<=MAX_BYTES or count!=(size+CHUNK-1)//CHUNK or index>=count:raise ValueError('Invalid frame layout')
        if len(part)!=min(CHUNK,size-index*CHUNK):raise ValueError('Invalid fragment size')
        if self.layout not in (None,(count,size)):raise ValueError('Frame layout changed')
        self.layout=(count,size);self.parts[index]=part
        return b''.join(self.parts[i] for i in range(count)) if len(self.parts)==count else None
