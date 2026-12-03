"""Package tracked project code, measured results and deliverables; exclude runtime assets."""
from pathlib import Path
import argparse,hashlib,json,subprocess,zipfile,shutil
ROOT=Path(__file__).resolve().parents[1]
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--destination',type=Path,required=True);a=p.parse_args();a.destination.mkdir(parents=True,exist_ok=True)
 files=subprocess.check_output(['git','ls-files','--cached','-z'],cwd=ROOT).decode('utf8').split('\0');files=[ROOT/x for x in files if x and (ROOT/x).is_file()]
 forbidden=[x for x in files if any(part in {'.venv','work','raw','weights','features','checkpoints','maps'} for part in x.relative_to(ROOT).parts)]
 if forbidden:raise RuntimeError('Runtime asset accidentally staged: '+str(forbidden[:3]))
 archive=a.destination/'实验四_代码与成果整理包.zip'
 with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for path in files:z.write(path,Path('实验四')/path.relative_to(ROOT))
 selected=[*sorted((ROOT/'deliverables/report').glob('*.docx')),*sorted((ROOT/'deliverables/report').glob('*.pdf')),*sorted((ROOT/'deliverables/presentation').glob('*.pptx')),*sorted((ROOT/'deliverables/presentation').glob('*.pdf'))]
 for path in selected:shutil.copy2(path,a.destination/path.name)
 guides=a.destination/'讲解与迁移材料';shutil.copytree(ROOT/'deliverables/guides',guides,dirs_exist_ok=True)
 manifest=dict(archive=archive.name,archive_sha256=digest(archive),archive_bytes=archive.stat().st_size,project_file_count=len(files),
  includes='Code, configs, measured CSV/JSON evidence, plots, report, slides and guides',excludes='Raw dataset, model weights, fitted checkpoints, feature/map caches, venv, work and Git objects',
  local_complete_project=str(ROOT),files=[dict(path=x.name,sha256=digest(x),bytes=x.stat().st_size) for x in selected])
 (a.destination/'交付清单.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
 print(json.dumps({k:v for k,v in manifest.items() if k!='files'},ensure_ascii=True,indent=2))
if __name__=='__main__':main()
