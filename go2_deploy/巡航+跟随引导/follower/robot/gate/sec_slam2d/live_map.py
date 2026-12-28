"""Standalone extract of the shared atomic writer. No map process."""
import json, os

def atomic(path,value,encoder=None):
    raw=encoder.snapshot(value) if encoder is not None else json.dumps(value,separators=(',',':'))
    tmp=path.with_suffix('.tmp');tmp.write_text(raw);os.replace(tmp,path)
