"""Render actual final-system inference in the unchanged interface layout."""
from pathlib import Path
import sys,json,subprocess,tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
from demo.app_v2 import app
R=Path(__file__).resolve().parents[1];O=R/'outputs/acceptance'
client=TestClient(app)
response=client.post('/api/analyze',params=dict(category='breakfast_box',split='logical',stem='000'))
assert response.status_code==200
r=response.json();assert r['verdict']['method']=='B1'
html=(R/'demo/index_v2.html').read_text(encoding='utf-8')
html=html.replace('init();',"CAT='breakfast_box';render("+json.dumps(r)+");$('#status').textContent='breakfast_box / logical / 000 — 真实推理响应';")
with tempfile.TemporaryDirectory(dir=R/'work') as tmp:
 p=Path(tmp)/'capture.html';p.write_text(html,encoding='utf-8')
 cmd=[r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe','--headless','--disable-gpu','--hide-scrollbars','--user-data-dir='+str(Path(tmp)/'profile'),'--window-size=1440,1100','--virtual-time-budget=4000','--screenshot='+str(O/'final_system.png'),p.as_uri()]
 subprocess.run(cmd,check=True,timeout=35,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
(O/'screenshot_evidence.json').write_text(json.dumps(dict(category='breakfast_box',split='logical',stem='000',verdict=r['verdict'],capture='Actual API inference response rendered by original HTML render function in headless Edge; no manual GUI claim'),ensure_ascii=False,indent=2),encoding='utf-8')
print('captured actual inference response',r['verdict']['status'])

