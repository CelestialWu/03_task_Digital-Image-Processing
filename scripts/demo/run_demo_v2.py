import os
import sys
from pathlib import Path

os.environ['USE_TF'] = '0'
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import uvicorn

if __name__ == '__main__':
    uvicorn.run('demo.app_v2:app', host='127.0.0.1', port=8765)
