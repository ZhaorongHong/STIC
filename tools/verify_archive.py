import hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
count=0
for line in (root/'checksums.sha256').read_text(encoding='utf-8').splitlines():
    expected,name=line.split('  ',1)
    with (root/name).open('rb') as f: actual=hashlib.file_digest(f,'sha256').hexdigest()
    if actual!=expected: raise ValueError(f'Checksum mismatch: {name}')
    count+=1
print('Verified',count,'files')
