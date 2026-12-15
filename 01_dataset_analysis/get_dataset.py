"""Download the AInception SL300 dataset files used by this project from Zenodo and check their MD5.

The dataset is too large for GitHub (about 111 GB for the eight variants), so it is not in the repository.
Source: The AInception Consortium (2025), The AInception Dataset, v1, Zenodo, https://doi.org/10.5281/zenodo.17659656
(licence CC BY 4.0). The MD5 values below are the ones published on the Zenodo record and used in md5check.py.

Where the files go: the folder in the environment variable AINCEPTION_DIR, otherwise a folder named "AInception" next
to the project folder (the same default as the other scripts).

Usage (Python 3, standard library only):
    python 01_dataset_analysis/get_dataset.py                 # all eight variants (about 111 GB)
    python 01_dataset_analysis/get_dataset.py --variants 10    # only variant 10 (about 15 GB; the variant the REPLAY view reads)
    python 01_dataset_analysis/get_dataset.py --check          # only check the MD5 of files already downloaded
A partly downloaded file is resumed when the server allows it; a finished file with the right MD5 is skipped.
"""
import argparse, hashlib, os, shutil, sys, time, urllib.request

RECORD = 'https://zenodo.org/records/17659656/files/{}?download=1'
MD5 = {'2': '5e3f48ea5082ce050ea2b6fd45c250b6', '4': '6c1b8ae1fc7397ef0546eeb36f840835',
       '5': '4930200a752c0a06e064325e6b7aca3a', '6': '83a52d0eb98049c4f411159d92894bd3',
       '7': '13a2fcba6a4690ca514278ce6ad2d4cf', '8': '482204971906b47e6b96449a8616f36a',
       '9': '8b7a7eea81ff55db146c3a25ee5efe9c', '10': 'f786920d5d0f25b87ec874f52c5a9f09'}
SIZE_GB = {'2': 21.1, '4': 12.7, '5': 13.7, '6': 11.3, '7': 9.7, '8': 13.5, '9': 14.2, '10': 15.1}   # as shown on Zenodo

def default_dir():
    here = os.path.dirname(os.path.abspath(__file__))                      # .../<project>/01_dataset_analysis
    return os.environ.get('AINCEPTION_DIR') or os.path.join(os.path.dirname(os.path.dirname(here)), 'AInception')

def md5_of(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()

def download(url, dest, tries=5):
    part = dest + '.part'
    for t in range(1, tries + 1):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(url, headers={'User-Agent': 'fyp-dataset-download'})
        if have: req.add_header('Range', f'bytes={have}-')
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206: have = 0                       # server ignored the range: start again
                total = have + int(r.headers.get('Content-Length') or 0)
                with open(part, 'ab' if have else 'wb') as f:
                    done, t0, last = have, time.time(), 0
                    for b in iter(lambda: r.read(1 << 20), b''):
                        f.write(b); done += len(b)
                        if time.time() - last > 5:
                            last = time.time(); mb = (done - have) / 1e6 / max(time.time() - t0, 1e-6)
                            print(f'\r  {done / 1e9:6.2f} / {total / 1e9:6.2f} GB  {mb:5.1f} MB/s', end='', flush=True)
            print(); os.replace(part, dest); return True
        except Exception as ex:
            print(f'\n  attempt {t} failed ({type(ex).__name__}: {ex}); retrying in {10 * t} s', flush=True); time.sleep(10 * t)
    return False

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--variants', nargs='+', default=sorted(MD5, key=int), choices=sorted(MD5, key=int))
    ap.add_argument('--dir', default=default_dir(), help='target folder (default: AINCEPTION_DIR or ../AInception)')
    ap.add_argument('--check', action='store_true', help='only check the MD5 of files already in the folder')
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    need = sum(SIZE_GB[v] for v in a.variants if not os.path.exists(os.path.join(a.dir, f'SL300_variant_{v}.zip')))
    free = shutil.disk_usage(a.dir).free / 1e9
    print(f'Folder: {a.dir}\nVariants: {", ".join(a.variants)}  (to download about {need:.1f} GB; free space {free:.1f} GB)')
    if not a.check and need > free:
        sys.exit('Not enough free space - free some space or choose fewer variants with --variants.')
    bad = []
    for v in a.variants:
        name = f'SL300_variant_{v}.zip'; path = os.path.join(a.dir, name)
        if not os.path.exists(path):
            if a.check: print(f'{name}: missing'); bad.append(name); continue
            print(f'{name}: downloading (about {SIZE_GB[v]} GB)')
            if not download(RECORD.format(name), path): print(f'{name}: download FAILED'); bad.append(name); continue
        print(f'{name}: checking MD5 ...', end=' ', flush=True)
        ok = md5_of(path) == MD5[v]; print('OK' if ok else 'WRONG')
        if not ok: bad.append(name); print(f'  delete {path} and run the script again')
    print('All files OK.' if not bad else f'Problems: {", ".join(bad)}')
    sys.exit(1 if bad else 0)

if __name__ == '__main__':
    main()
