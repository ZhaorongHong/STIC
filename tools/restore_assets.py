import argparse, hashlib, json, zipfile
from pathlib import Path

root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description='Verify and restore release assets into the repository.')
parser.add_argument('directory',type=Path)
args=parser.parse_args()
for asset in json.loads((root/'release_assets.json').read_text(encoding='utf-8')):
    path=args.directory/asset['name']
    with path.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    if digest!=asset['sha256']: raise ValueError(f'Checksum mismatch: {path}')
    with zipfile.ZipFile(path) as archive:
        for item in archive.infolist():
            target=(root/item.filename).resolve()
            if not target.is_relative_to(root): raise ValueError('Unsafe archive path')
        archive.extractall(root)
    print('restored',path.name)
