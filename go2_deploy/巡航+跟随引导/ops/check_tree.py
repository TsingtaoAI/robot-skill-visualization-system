"""Inspect the git index for private deployment data and unexpected binary objects."""
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
DENY_DIRS = {'__pycache__','node_modules','.venv','data','logs','runtime','maps','saved_map',
             'live_sessions','person_enrollment','.private','_person_runtime','voices'}
DENY_NAMES = {'config.json','vlm_config.yaml','credentials.json','access_token.json','server.json','ssh_config','id_rsa','id_ed25519','.env','known_hosts'}
DENY_EXTS = {'.env','.key','.pem','.p12','.pfx','.log','.jsonl','.db','.jpg','.jpeg','.wav','.mp4',
             '.pgm','.pcd','.png','.zip','.gz','.pt','.onnx','.engine','.so','.whl','.pyc','.bundle'}
PATTERNS = {
    'SSH or signing key': rb'-----BEGIN (?:EC |OPENSSH |RSA |DSA |ENCRYPTED )?PRIVATE KEY-----',
    'API credential': rb'\b(?:sk-[A-Za-z0-9_-]{24,}|gh[pousr]_[a-zA-Z0-9]{30,}|github_pat_[a-zA-Z0-9_]{30,}|AKIA[A-Z0-9]{16})\b',
    'URL with credentials': rb'https?://[^:\s/@]{1,64}:[^\s/@]{2,120}@',
    'local workstation path': rb'(?i)\b[A-Z]:[\\/]+Users[\\/]+[^\\/\s]{2,}',
    'literal secret': rb'''(?i)["']?(?:api_key|password|access_token|secret_key)["']?\s*[:=]\s*["'][a-z0-9+/_.=-]{25,}["']''',
}

def check():
    names = subprocess.check_output(['git','ls-files','-z','--cached'], cwd=ROOT)
    names = [n.decode() for n in names.split(b'\0') if n]
    if not names:
        raise RuntimeError('No files in Git index')
    problems = []
    # Read the staged bytes, including any deletion or addition not reflected on disk.
    process = subprocess.Popen(['git','cat-file','--batch'], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        for name in names:
            path = PurePosixPath(name)
            allowed_media = path.as_posix() == 'docs/media/go2-simulation-cover.png'
            if (path.name in DENY_NAMES or (path.suffix.lower() in DENY_EXTS and not allowed_media) or
                    DENY_DIRS.intersection(path.parts) or path.name.startswith('.env.')):
                problems.append((name,'private file or generated data'))
            if '\n' in name or '\r' in name:
                raise ValueError('Unexpected line break in a source filename')
            process.stdin.write(b':'+name.encode()+b'\n')
            process.stdin.flush()
            oid, kind, size = process.stdout.readline().split()
            if kind != b'blob' or int(size)>2*1024*1024:
                raise ValueError('Unexpected large or non-file object: '+name)
            data = process.stdout.read(int(size))
            if process.stdout.read(1) != b'\n':
                raise ValueError('Invalid Git object stream')
            # PDF manuals are intentional repository assets. Keep rejecting
            # other binary blobs so generated data and runtime artifacts do
            # not enter the source repository.
            if b'\0' in data and path.suffix.lower() not in {'.pdf'} and not allowed_media:
                problems.append((name,'binary'))
            for reason, expression in PATTERNS.items():
                if re.search(expression,data):
                    problems.append((name,reason))
    finally:
        process.stdin.close()
        process.stdout.close()
        if process.wait(timeout=10):
            raise RuntimeError('Git object reader failed')
    for name,reason in problems:
        print(reason, name, file=sys.stderr)
    print(f'Checked {len(names)} Git files, {len(problems)} issues. Pattern check only.')
    return bool(problems)

if __name__ == '__main__':
    sys.exit(check())
