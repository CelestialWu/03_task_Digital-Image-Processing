"""Resumable download of the official CSAD pretrained bundle (Google Drive)."""
import sys
import time
from pathlib import Path

import requests

FID = '1V_X0sMFgpplAZhH4_iCjiqNs1AIXAxT3'
URL = f'https://drive.usercontent.google.com/download?id={FID}&export=download&confirm=t'
DEST = Path('work/third_party/CSAD/ckpt/csad_pretrained.zip')
DEST.parent.mkdir(parents=True, exist_ok=True)

total = 841601932
for attempt in range(40):
    have = DEST.stat().st_size if DEST.exists() else 0
    if have >= total:
        print('complete', have, flush=True)
        break
    headers = {'Range': f'bytes={have}-'} if have else {}
    try:
        with requests.get(URL, headers=headers, stream=True, timeout=(20, 120)) as r:
            if r.status_code not in (200, 206):
                print('status', r.status_code, flush=True)
                time.sleep(5)
                continue
            mode = 'ab' if have and r.status_code == 206 else 'wb'
            if mode == 'wb':
                have = 0
            with open(DEST, mode) as f:
                for chunk in r.iter_content(1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        have += len(chunk)
        print('progress', have, '/', total, flush=True)
    except Exception as exc:
        print('retry', attempt, type(exc).__name__, str(exc)[:120], flush=True)
        time.sleep(3)
print('final size', DEST.stat().st_size if DEST.exists() else 0, flush=True)
