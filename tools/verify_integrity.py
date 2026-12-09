"""Validate the release manifest without modifying files."""
from pathlib import Path
import hashlib
import sys
root = Path(__file__).resolve().parents[1]
errors = []
count = 0
for line in (root/'MANIFEST_SHA256.txt').read_text(encoding='utf-8').splitlines():
    digest, name = line.split('  ', 1)
    p = root/name
    count += 1
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
        errors.append(name)
print(f'{count-len(errors)}/{count} files verified')
for name in errors:
    print('Mismatch:', name)
sys.exit(bool(errors))
