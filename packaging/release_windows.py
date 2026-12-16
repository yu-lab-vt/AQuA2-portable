"""Prepare frozen-app checks and deterministic, cache-free release assets."""
import hashlib
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path


def prepare(directory):
    import numpy as np
    import tifffile
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    movie = rng.integers(100, 125, size=(60, 36, 36), dtype=np.uint16)
    movie[20:35, 12:24, 12:24] += 100
    tifffile.imwrite(directory/'recording.tif', movie, photometric='minisblack', metadata={'axes': 'TYX'})
    volume = rng.integers(100, 200, size=(10, 4, 20, 20), dtype=np.uint16)
    tifffile.imwrite(directory/'volume.tif', volume, photometric='minisblack', metadata={'axes': 'TZYX'})
    config = dict(output=str(directory/'report'), tiff=str(directory/'recording.tif'),
                  volume=str(directory/'volume.tif'), analysis=True, require_gpu=False)
    (directory/'verify.json').write_text(json.dumps(config, indent=2)+'\n', encoding='utf-8')


def package(tag, application, destination):
    if not re.fullmatch(r'v\d+\.\d+\.\d+(?:-[A-Za-z0-9.]+)?', tag):
        raise ValueError('Invalid release tag')
    root = Path(__file__).resolve().parents[1]
    application, destination = Path(application).resolve(), Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    for name in ('AQuA2.exe', '_internal/LICENSE', '_internal/README.md', '_internal/THIRD_PARTY_NOTICES.md'):
        if not (application/name).is_file():
            raise FileNotFoundError(name)
    archives = [destination/f'AQuA2-portable-{tag}-windows-x64.zip',
                destination/f'AQuA2-portable-{tag}-source.zip']
    with zipfile.ZipFile(archives[0], 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(application.rglob('*')):
            if not path.is_file():
                continue
            if '__pycache__' in path.parts or path.suffix.lower() in ('.pyc', '.nbc', '.nbi', '.log'):
                continue
            archive.write(path, Path('AQuA2-portable')/path.relative_to(application))
    subprocess.run(['git', '-c', f'safe.directory={root.as_posix()}', '-C', str(root),
                    'archive', '--format=zip', f'--prefix=AQuA2-portable-{tag}-source/',
                    '-o', str(archives[1]), tag], check=True)
    sums = []
    for path in archives:
        with zipfile.ZipFile(path) as archive:
            bad = archive.testzip()
            if bad:
                raise ValueError('ZIP CRC failed: '+bad)
            if any('__pycache__' in name.split('/') or Path(name).suffix.lower() in ('.pyc', '.nbc', '.nbi') for name in archive.namelist()):
                raise ValueError('Compiled cache found in archive')
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        sums.append(f'{digest}  {path.name}')
        print(f'{path.name}: {path.stat().st_size} bytes')
    (destination/'SHA256SUMS.txt').write_text('\n'.join(sums)+'\n', encoding='ascii')


if __name__ == '__main__':
    if sys.argv[1] == 'prepare':
        prepare(sys.argv[2])
    elif sys.argv[1] == 'package':
        package(*sys.argv[2:])
    else:
        raise SystemExit('Use prepare DIRECTORY or package TAG APPLICATION DESTINATION')
