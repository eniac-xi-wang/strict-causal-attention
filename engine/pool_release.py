"""Names and storage layout of the append-only document pool."""
from common import DATA

BASE = 'document-v2'
EXTENDED = 'document-v2-33b'
TARGET = 33_000_000_000
SUFFIX_SEED = 2026112103


def default_version():
    return EXTENDED if (DATA/EXTENDED/'full/manifest.json').is_file() else BASE
