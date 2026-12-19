"""Fetch a revision-pinned LOCO category mirror, verifying HF Git/LFS hashes.

V2 generalised version: works for any category without touching the V1 script.
Usage: python scripts/data/v2_download.py --category screw_bag [--workers 8]
"""
import argparse, concurrent.futures, hashlib, json, time
from pathlib import Path
from urllib.parse import quote
import requests

ROOT = Path(__file__).resolve().parents[2]
REPO = 'Rafa612/mvtec_loco'
REVISION = '839fee8178c10d2e50afddc671238ba85d9975d9'


def request(url, retries=6, timeout=(20, 120)):
    error = None
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=timeout)
            r.raise_for_status()
            return r
        except requests.RequestException as exc:
            error = exc
            time.sleep(min(attempt + 1, 6))
    raise error


def checksum(data, item):
    if 'lfs' in item:
        return hashlib.sha256(data).hexdigest() == item['lfs']['oid']
    return hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest() == item['oid']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--category', required=True)
    p.add_argument('--workers', type=int, default=8)
    a = p.parse_args()
    cat = a.category
    out = ROOT / 'data/raw' / cat
    meta = ROOT / 'data' / f'source_manifest_{cat}.json'
    out.mkdir(parents=True, exist_ok=True)
    if meta.exists():
        items = json.loads(meta.read_text(encoding='utf-8'))['files']
    else:
        url = f'https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}/{cat}?recursive=true&limit=1000'
        items = []
        while url:
            r = request(url)
            items.extend(x for x in r.json() if x['type'] == 'file')
            url = r.links.get('next', {}).get('url')
        items = [x for x in items if Path(x['path']).suffix in ('.png', '.json', '.txt')]
        meta.write_text(json.dumps(dict(repo=REPO, revision=REVISION, prefix=cat,
            official='https://www.mvtec.com/research-teaching/datasets/mvtec-loco-ad',
            license='CC BY-NC-SA 4.0', official_archive_verified=False, files=items), indent=2), encoding='utf-8')
    items.sort(key=lambda x: (0 if '/train/' in x['path'] else 1, x['path']))
    print(f'{cat}: files {len(items)}, bytes {sum(x["size"] for x in items):,}', flush=True)

    def fetch(item):
        rel = Path(item['path']).relative_to(cat)
        dest = out / rel
        if dest.exists() and checksum(dest.read_bytes(), item):
            return str(rel), 'cached'
        data = request(f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{quote(item["path"])}?download=true').content
        if not checksum(data, item):
            raise ValueError(f'Checksum mismatch: {rel}')
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + '.part')
        tmp.write_bytes(data)
        tmp.replace(dest)
        return str(rel), 'downloaded'

    errors = []
    with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
        jobs = {pool.submit(fetch, item): item for item in items}
        for n, job in enumerate(concurrent.futures.as_completed(jobs), 1):
            try:
                job.result()
                if n % 50 == 0 or n == len(items):
                    print(cat, n, '/', len(items), flush=True)
            except Exception as exc:
                errors.append({'path': jobs[job]['path'], 'error': str(exc)})
                print('ERROR', jobs[job]['path'], type(exc).__name__, flush=True)
    (ROOT / 'outputs/logs').mkdir(parents=True, exist_ok=True)
    (ROOT / 'outputs/logs' / f'download_{cat}.json').write_text(json.dumps(dict(
        category=cat, requested=len(items), succeeded=len(items) - len(errors), errors=errors), indent=2), encoding='utf-8')
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
