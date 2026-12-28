"""Unpack the exact donor libraries to a private directory only."""
from pathlib import Path
import gzip, json, hashlib
root=Path(__file__).resolve().parents[1]
src=root/'deps/jetson-libs'
dest=root/'robot/native/jetson'
dest.mkdir(exist_ok=True)
for name,digest in json.loads((src/'SHA256.json').read_bytes()).items():
    if Path(name).name!=name or not name.startswith('lib'):
        raise ValueError(name)
    h=hashlib.sha256()
    temp=dest/(name+'.partial')
    with gzip.open(src/(name+'.gz')) as s, temp.open('wb') as out:
        for b in iter(lambda:s.read(1024*1024),b''):
            h.update(b)
            out.write(b)
    if h.hexdigest()!=digest:
        raise ValueError('Bad GPU library: '+name)
    temp.replace(dest/name)
print('Private inference libraries verified.')

