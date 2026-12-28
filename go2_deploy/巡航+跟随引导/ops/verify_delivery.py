"""Read-only file integrity check for an extracted Go2 Studio edition (Python 3.8+)."""
import hashlib
from pathlib import Path, PurePosixPath
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'SHA256SUMS'

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def verify():
    files = {}
    for line in MANIFEST.read_text(encoding='utf-8').splitlines():
        expected, sep, name = line.partition('  ')
        relative = PurePosixPath(name)
        if (not sep or not name or not re.fullmatch(r'[0-9a-f]{64}', expected)
                or relative.is_absolute() or '..' in relative.parts or '\\' in name
                or ':' in name or relative.as_posix() != name or name in files):
            raise ValueError('Invalid entry in SHA256SUMS')
        files[name] = expected
    if not {'README.md','DELIVERY.txt','ops/verify_delivery.py','START_HERE.html'} <= files.keys():
        raise ValueError('Incomplete or empty manifest')
    failed = []
    print('Verifying {} files under {} ...'.format(len(files), ROOT.name), flush=True)
    for name, expected in files.items():
        path = ROOT / name
        try:
            path.resolve().relative_to(ROOT)
            if path.is_symlink() or not path.is_file():
                failed.append((name,'missing or linked'))
            elif sha256(path) != expected:
                failed.append((name,'changed'))
        except (OSError, ValueError) as error:
            failed.append((name,str(error)))
    if failed:
        for path, why in failed:
            print('FAIL  {} ({})'.format(path, why), file=sys.stderr)
        print('Extract a fresh copy and compare the archive hash with the sender.',file=sys.stderr)
        return 1
    print('OK. All {} listed files match SHA256SUMS.'.format(len(files)))
    print('Only listed files were checked. This check does not authenticate the sender.')
    return 0

if __name__ == '__main__':
    try:
        sys.exit(verify())
    except (OSError, ValueError) as error:
        sys.exit('Cannot verify this delivery: {}'.format(error))
