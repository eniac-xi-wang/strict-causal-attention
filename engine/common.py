import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent
DATA = Path(os.environ.get('DF_DATA_ROOT', SPEC / 'data'))
EOS = 50256
CONTEXT = 2048


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.%d.tmp' % os.getpid())
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)

def load(path):
    return json.loads(path.read_text())

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()
