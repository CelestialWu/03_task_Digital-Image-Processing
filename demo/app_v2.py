"""V2 interactive demo: real inference for four LOCO categories."""
import base64
import io
import json
import os
import time
from pathlib import Path

os.environ['USE_TF'] = '0'
import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from PIL import Image

from src.common import ROOT, seed_all
from src.v2_data import CATEGORIES, files, read_rgb
from src.v2_pipeline import V2Pipeline

seed_all(42)
app = FastAPI(title='工业逻辑异常检测')
FINAL_METHOD = json.loads((ROOT / 'configs/final_method.json').read_text(encoding='utf-8'))['method']
_cache = {}

PALETTE = np.array([
    [230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200],
    [245, 130, 48], [145, 30, 180], [70, 240, 240], [240, 50, 230],
])


def available(cat):
    return (ROOT / 'outputs/v2' / cat / 'checkpoints' / 'deep.joblib').exists()


def get_pipe(cat):
    if cat not in _cache:
        if cat not in CATEGORIES or not available(cat):
            raise HTTPException(404, f'类别 {cat} 尚未完成 V2 建模')
        pipe = V2Pipeline(cat)
        cal = ROOT / 'outputs/v2' / cat / 'experiment' / 'calibration.json'
        if cal.exists():
            pipe.load_calibration(json.loads(cal.read_text()))
        _cache[cat] = pipe
    return _cache[cat]


def png(arr):
    b = io.BytesIO()
    Image.fromarray(arr.astype('uint8')).save(b, format='PNG')
    return base64.b64encode(b.getvalue()).decode()


def heat_rgb(can, heat, scale, alpha=0.55):
    h = cv2.resize(heat.astype(np.float32), (can.shape[1], can.shape[0]), interpolation=cv2.INTER_LINEAR)
    n = np.clip(h / max(scale, 1e-8), 0, 2) / 2
    cm = cv2.applyColorMap((n * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[:, :, ::-1]
    a = np.clip(h / max(scale, 1e-8), 0, 1)[..., None] * alpha
    return (can * (1 - a) + cm * a).astype(np.uint8)


def composition_rgb(label_map):
    out = np.zeros((*label_map.shape, 3), np.uint8)
    for i in range(len(PALETTE)):
        out[label_map == i] = PALETTE[i]
    out[label_map < 0] = 30
    return out


def relation_rgb(can, comps):
    out = can.copy()
    pts = [c['centroid'] for c in comps]
    if len(pts) > 1:
        d = np.linalg.norm(np.array(pts)[:, None] - np.array(pts)[None], axis=-1)
        np.fill_diagonal(d, np.inf)
        for i in range(len(pts)):
            for j in np.argsort(d[i])[:2]:
                if i < j:
                    cv2.line(out, tuple(np.int32(pts[i])), tuple(np.int32(pts[j])), (255, 255, 255), 1)
    for c in comps:
        color = PALETTE[c['label'] % len(PALETTE)].tolist()
        cv2.circle(out, tuple(np.int32(c['centroid'])), max(4, int(np.sqrt(c['area']) / 4)), color, -1)
        cv2.circle(out, tuple(np.int32(c['centroid'])), max(4, int(np.sqrt(c['area']) / 4)), (255, 255, 255), 1)
    return out


def overlay(can, mask):
    out = can.copy().astype(np.float32)
    out[mask] = 0.5 * out[mask] + 0.5 * np.array([0, 255, 0])
    return out.astype(np.uint8)


@app.get('/', response_class=HTMLResponse)
def home():
    return (ROOT / 'demo/index_v2.html').read_text(encoding='utf8')


@app.get('/api/categories')
def api_categories():
    return [dict(id=c, name=CATEGORIES[c], available=available(c)) for c in CATEGORIES]


@app.get('/api/samples/{cat}')
def api_samples(cat: str):
    if cat not in CATEGORIES:
        raise HTTPException(404)
    out = []
    for split in ('test_good', 'logical', 'structural'):
        for p in files(cat, split)[:3]:
            out.append(dict(split=split, stem=p.stem,
                            name={'test_good': '正常', 'logical': '逻辑异常',
                                  'structural': '结构异常'}[split] + f' {p.stem}'))
    return out


@app.get('/api/sample/{cat}/{split}/{stem}')
def api_sample(cat: str, split: str, stem: str):
    folder = {'test_good': 'good', 'logical': 'logical_anomalies',
              'structural': 'structural_anomalies'}[split]
    p = ROOT / 'data/raw' / cat / 'test' / folder / (stem + '.png')
    if not p.exists():
        raise HTTPException(404)
    return Response(p.read_bytes(), media_type='image/png')


@app.post('/api/analyze')
async def api_analyze(request: Request, category: str, split: str = 'test_good', stem: str = ''):
    content = await request.body()
    start = time.perf_counter()
    if split and stem and not content:
        folder = {'test_good': 'good', 'logical': 'logical_anomalies',
                  'structural': 'structural_anomalies'}[split]
        rgb = read_rgb(ROOT / 'data/raw' / category / 'test' / folder / (stem + '.png'))
    else:
        if len(content) > 30_000_000:
            raise HTTPException(413, '图像超过 30MB')
        try:
            with Image.open(io.BytesIO(content)) as im:
                rgb = np.array(im.convert('RGB'))
        except Exception:
            raise HTTPException(400, '无法解码图像')
    pipe = get_pipe(category)
    raw = pipe.raw(rgb)
    r = pipe.finish(raw)
    can = raw['prepared']['can']
    comps = raw['deep']['components']
    scores = {}
    for m in ['T0', 'T1', 'T2', 'C0', 'C1', 'C2', 'B1', 'B2', 'D0', 'F_mean', 'F_max']:
        if m in r['scores']:
            scores[m] = dict(score=float(r['scores'][m]),
                             threshold=float(pipe.calibration['thresholds'][m]) if pipe.calibration else None,
                             abnormal=bool(r['decisions'][m]) if 'decisions' in r else None)
    scale = pipe.calibration['map_scales']['C0'] if pipe.calibration else float(r['maps']['C0'].max())
    v1scale = pipe.calibration['v1']['map_scales']['local'] if pipe.calibration else 1.0
    comp_table = [dict(id=i + 1, label=int(c['label']), area=int(c['area']),
                       area_frac=round(float(c['area']) / max(int(raw['prepared']['mcan'].sum()), 1), 4),
                       cx=round(float(c['centroid'][0]) / can.shape[1], 3),
                       cy=round(float(c['centroid'][1]) / can.shape[0], 3)) for i, c in enumerate(comps)]
    # --- industrial-style verdict (all values from real inference) ---
    app_score = float(r['scores']['D0'])
    app_ng = bool(r['decisions']['D0'])
    logic_ng = bool(r['decisions']['C0'])
    fused_ng = bool(r['decisions']['F_mean'])
    label_score = raw['deep']['component_score']
    suspect = None
    if comps:
        best_label = int(np.argmax(label_score))
        cand = [c for c in comps if c['label'] == best_label]
        if cand:
            xs = [c['bbox'][0] for c in cand]
            ys = [c['bbox'][1] for c in cand]
            xe = [c['bbox'][0] + c['bbox'][2] for c in cand]
            ye = [c['bbox'][1] + c['bbox'][3] for c in cand]
            suspect = dict(label=best_label, bbox=[min(xs), min(ys), max(xe), max(ye)],
                           components=len(cand),
                           area_frac=round(sum(c['area'] for c in cand) /
                                           max(int(raw['prepared']['mcan'].sum()), 1), 4))
    verdict = dict(status='NG' if r['decisions'][FINAL_METHOD] else 'OK',
                   rule='B1 分数超过本类别正常验证阈值即 NG',
                   method=FINAL_METHOD, primary_score=float(r['scores'][FINAL_METHOD]),
                   primary_threshold=float(pipe.calibration['thresholds'][FINAL_METHOD]),
                   appearance_score=app_score, appearance_ng=app_ng,
                   logic_score=float(r['scores']['C0']), logic_ng=logic_ng,
                   fused_score=float(r['scores']['F_mean']), fused_ng=fused_ng,
                   suspect=suspect,
                   reasons=[x['feature'] for x in raw['deep']['explanation']['items'][:3]])
    return dict(
        category=category, seconds=time.perf_counter() - start,
        input=png(cv2.resize(rgb, (672, 336))),
        foreground=png(cv2.resize(overlay(can, raw['prepared']['mcan']), (672, 336))),
        canonical=png(cv2.resize(can, (672, 336))),
        composition=png(cv2.resize(composition_rgb(raw['deep']['label_map']), (672, 336), interpolation=cv2.INTER_NEAREST)),
        relations=png(cv2.resize(relation_rgb(can, comps), (672, 336))),
        heat_c2=png(cv2.resize(heat_rgb(can, r['maps']['C0'], scale), (672, 336))),
        heat_b2=png(cv2.resize(heat_rgb(can, cv2.resize(r['maps'][FINAL_METHOD], (can.shape[1], can.shape[0])), 1.0), (672, 336))),
        scores=scores, components=comp_table,
        verdict=verdict,
        explanation=raw['deep']['explanation'],
        traditional_explanation=raw['trad']['explanation'],
        note='最终判定采用 B1，各类别阈值由正常验证集标定。元件区域与偏差为辅助检查信息，不作为 B1 的因果解释。')
