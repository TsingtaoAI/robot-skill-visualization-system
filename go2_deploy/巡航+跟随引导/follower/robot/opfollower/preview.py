"""One atomic preview packet keeps displayed pixels and selectable IDs together."""
import json
import struct

def pack_preview(state,jpeg):
    meta={k:state[k] for k in ('session','frames','width','height','tracks','target','updated')}
    meta['capture_monotonic']=state.get('capture_monotonic',state['updated'])
    encoded=json.dumps(meta,separators=(',',':'),allow_nan=False).encode('utf-8')
    return struct.pack('<I',len(encoded))+encoded+jpeg

def preview_meta(packet):
    if len(packet)<4:raise ValueError('Truncated preview packet')
    size=struct.unpack('<I',packet[:4])[0]
    if size>len(packet)-4:raise ValueError('Truncated preview metadata')
    return json.loads(packet[4:4+size])

def cycle_delay(start,finish,hz):
    return max(0.,1./hz-(finish-start))
