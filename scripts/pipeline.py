"""Publication release CLI. Frozen evidence is never overwritten.

Commands:
  verify   : reconcile archived 24h inputs, classifications and source hashes.
  publish  : derive manuscript tables/plots from verified *frozen* CSV evidence.
  reproduce: run BOTH original 36-case campaigns into a fresh timestamped directory;
             never silently promote new numerical results to publication evidence.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,os,subprocess,sys,datetime,math
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
R=Path(__file__).resolve().parents[1]; E=R/'evidence/original_24h'
STRESS=('nominal','load_plus_5pct','pv_minus_5pct');POLICY=('deterministic','fixed_2kg','adaptive_release');OFFSET=(1200,3200,5200,7200)
def rows(path):
 with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def require(ok,msg):
 if not ok:raise AssertionError(msg)
def verify():
 c=rows(E/'gate4f_forecast_consistency/gate4f_cases.csv');a=rows(E/'gate4c_comparison/gate4c_cases.csv');tr=rows(E/'gate4f_forecast_consistency/gate4f_dispatch_trace.csv');pairs=rows(E/'gate4f_forecast_consistency/gate4f_paired_admissibility.csv')
 target={(s,p,str(o)) for s in STRESS for p in POLICY for o in OFFSET}
 for name,rs in [('aligned',a),('mismatch',c)]:require(len(rs)==36 and {(r['stress'],r['policy'],r['offset']) for r in rs}==target,f'{name} case matrix invalid')
 require(sum(x['strict_pass']=='True' for x in a)==36,'aligned strict mismatch')
 require(sum(x['strict_pass']=='True' for x in c)==12,'mismatch strict mismatch')
 require(sum(int(x['completed_steps'])==24 for x in c)==32,'completion mismatch')
 require(sum(int(x['completed_steps'])<24 for x in c)==4,'early stop mismatch')
 require(sum(x['status']=='COMPLETE_TARGET_MISSED' for x in c)==2,'terminal missed mismatch')
 require(sum(x['status']=='COMPLETE' and x['strict_pass']!='True' for x in c)==18,'other complete mismatch')
 require(len(pairs)==12 and sum(x['all_three_strict']=='True' for x in pairs)==4,'triplet mismatch')
 require(all(x['stress']=='nominal' for x in pairs if x['all_three_strict']=='True'),'non-nominal accepted triplet')
 require(len(tr)==sum(int(x['completed_steps']) for x in c)==858,'trace completeness mismatch')
 require(sum(int(x['emergency_release_count']) for x in c if x['policy']=='adaptive_release')==8,'release count mismatch')
 require(abs(max(abs(float(x['forecast_induced_soc_delta'])) for x in tr)-.0113315)<1e-6,'SOC mismatch')
 require(abs(max(abs(float(x['forecast_induced_h2_delta_kg'])) for x in tr)-.529511)<1e-6,'H2 mismatch')
 scientific=json.loads((R/'SCIENTIFIC_SOURCE_SHA256.json').read_text())
 for rel,h in scientific.items():
  p=R/rel;require(p.is_file() and digest(p)==h,'SCIENTIFIC SOURCE MODIFIED: '+rel)
 base=json.loads((R/'FROZEN_SHA256.json').read_text())
 for rel,h in base.items():
  p=R/rel;require(p.is_file() and digest(p)==h,'FROZEN FILE MISSING / CHANGED: '+rel)
 return {'status':'PASS','source':'frozen archived Windows experiment evidence, NOT fresh solver reproduction','aligned_strict':'36/36','mismatch_complete':'32/36','mismatch_strict':'12/36','mismatch_stopped':4,'accepted_nominal_triplets':4,'mismatch_executed_trace_rows':len(tr),'sha256_verified_files':len(base),'scientific_source_files_verified':len(scientific)}
def reproduce(out=None,time_limit=12.):
 stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
 root=R/'runs';root.mkdir(exist_ok=True)
 dest=(root/stamp if out is None else Path(out).resolve())
 require(dest.is_relative_to(root.resolve()),'Output must be under runs/')
 require(not dest.exists(),'Output exists; no overwrite: '+str(dest))
 dest.mkdir(parents=True)
 statuses={};env=os.environ.copy();env['PYTHONPATH']=str(R)+os.pathsep+env.get('PYTHONPATH','');env['PYTHONDONTWRITEBYTECODE']='1'
 for label,module in [('aligned','src.experiments.gate4c_comparison'),('mismatch','src.experiments.gate4f_forecast_consistency')]:
  sub=dest/label
  cmd=[sys.executable,'-m',module,'--out',str(sub),'--time-limit',str(time_limit)]
  # Both runs execute under the same environment; abort on first failure.
  outcome=subprocess.run(cmd,cwd=R,env=env,check=False)
  statuses[label]={'returncode':outcome.returncode,'command':cmd}
  if outcome.returncode:break
 report={'execution_type':'FRESH_REPLAY_NOT_ARCHIVED_EVIDENCE','status':'DONE' if len(statuses)==2 and all(v['returncode']==0 for v in statuses.values()) else 'FAILED','runs':statuses,'python':sys.version,'platform':sys.platform,'promoted_to_publication_evidence':False,'cross_platform_numerical_identity_verified':False}
 (dest/'execution_report.json').write_text(json.dumps(report,indent=2)+'\n')
 if report['status']=='DONE':
  (R/'LATEST_RUN.txt').write_text(dest.relative_to(R).as_posix()+'\n',encoding='utf-8')
 print(json.dumps(report,indent=2));return 0 if report['status']=='DONE' else 1
def latest_run():
 marker=R/'LATEST_RUN.txt'
 require(marker.exists(),'No completed local experiment: run pipeline.py first (or pass --source frozen).')
 path=(R/marker.read_text(encoding='utf-8').strip()).resolve()
 require(path.is_relative_to((R/'runs').resolve()),'Invalid latest-run path')
 require((path/'execution_report.json').exists(),'Missing execution receipt')
 report=json.loads((path/'execution_report.json').read_text(encoding='utf-8'))
 require(report.get('status')=='DONE','Latest experiment did not finish both campaigns')
 return path

def publish(source='latest'):
 from scripts.materials import build
 if source=='frozen':
  v=verify();build(v,source_root=None);return
 # 'latest' is the user's own new Python/HiGHS run. NEVER claim it matches frozen.
 root=latest_run()
 source_files=[root/'aligned/gate4c_cases.csv',root/'mismatch/gate4f_cases.csv',
               root/'mismatch/gate4f_dispatch_trace.csv',root/'mismatch/gate4f_paired_admissibility.csv']
 require(all(q.is_file() for q in source_files),'Incomplete local results: '+str(root))
 source_info={'status':'LOCAL_RESULTS','source':'fresh local replay, not previously certified historical outcomes',
              'run_directory':str(root.relative_to(R)),
              'trace_rows':len(rows(source_files[2]))}
 build(source_info,source_root=root)

def main():
 ap=argparse.ArgumentParser(description='PyCharm-ready: RUN without arguments to execute both campaigns and generate figures/tables.')
 ap.add_argument('command',nargs='?',default='all',choices=['all','verify','publish','reproduce'],
                 help='all (default): experiment + materials; reproduce: experiment only; publish: materials from latest local experiment')
 ap.add_argument('--out',help='New experiment directory, must be under runs/')
 ap.add_argument('--time-limit',type=float,default=12.,help='Seconds for each MILP optimisation attempt')
 ap.add_argument('--source',choices=['latest','frozen'],default='latest',help='publish: your latest run by default, or archived evidence explicitly')
 args=ap.parse_args()
 try:
  if args.command=='verify':print(json.dumps(verify(),indent=2));return 0
  if args.command=='publish':publish(args.source);return 0
  if args.command=='reproduce':return reproduce(args.out,args.time_limit)
  print('STEP 1/2: running both complete 36-case campaigns on this PC...',flush=True)
  status=reproduce(args.out,args.time_limit)
  if status:return status
  print('STEP 2/2: generating YOUR results CSVs, manuscript tables and Figures 3 & 4...',flush=True)
  publish('latest')
  print('SUCCESS: publication/tables, publication/figures, publication/reports',flush=True)
  return 0
 except Exception as exc:
  import traceback
  traceback.print_exc()
  print('FAIL:',exc,file=sys.stderr);return 1
if __name__=='__main__':sys.exit(main())
