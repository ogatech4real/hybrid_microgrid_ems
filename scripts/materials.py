"""Deterministic manuscript material generator using checked archived CSV records.
No synthetic points, no optimisation reruns, no development-96h materials.
"""
from __future__ import annotations
import csv, json, math
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.pipeline import R,E,rows,digest,require
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'savefig.dpi':300,'figure.dpi':130,'svg.hashsalt':'hydrogen-ems-publication-frozen-2026'})
T=R/'publication/tables';F=R/'publication/figures';M=R/'publication/reports'
POL=('deterministic','fixed_2kg','adaptive_release'); PN={'deterministic':'DET','fixed_2kg':'FIX','adaptive_release':'ADAPT'}
ST=('nominal','load_plus_5pct','pv_minus_5pct');SN={'nominal':'Nominal','load_plus_5pct':'Demand +5%','pv_minus_5pct':'PV -5%'}
manifest=[]
def table(name,headers,records,source,scope='main',note=''):
 path=T/(name+'.csv')
 with path.open('w',encoding='utf8',newline='') as f:
  w=csv.writer(f);w.writerow(headers);w.writerows(records)
 def latex(s):return str(s).replace('\\','\\textbackslash{}').replace('&',r'\&').replace('%',r'\%').replace('_',r'\_').replace('#',r'\#')
 col='l'+'r'*(len(headers)-1)
 ll=[r'\begin{table}[htbp]',r'\centering',r'\small',r'\begin{tabular}{'+col+'}',r'\hline',' & '.join(map(latex,headers))+r' \\',r'\hline']
 ll+=[' & '.join(map(latex,row))+r' \\' for row in records]
 ll +=[r'\hline',r'\end{tabular}',r'\end{table}']
 (T/(name+'.tex')).write_text('\n'.join(ll)+'\n',encoding='utf8')
 manifest.append({'item':name,'kind':'table','scope':scope,'output':str(path.relative_to(R)),'source':source,'note':note,'rows':len(records),'sha256':digest(path)})
def figure(fig,name,source,note):
 for ext in ['png','svg']:
  path=F/(name+'.'+ext)
  opts={'metadata':{'Date':None}} if ext=='svg' else {'metadata':{'Software':'Hydrogen EMS archived evidence plotting'}}
  fig.savefig(path,bbox_inches='tight',facecolor='white',**opts)
  manifest.append({'item':name,'kind':'figure','scope':'main','output':str(path.relative_to(R)),'source':source,'note':note,'sha256':digest(path)})
 plt.close(fig)
def build(validation,source_root=None):
 manifest.clear()
 for folder in [T,F,M]:folder.mkdir(parents=True,exist_ok=True)
 live=source_root is not None
 A=(source_root/'aligned') if live else (E/'gate4c_comparison')
 C=(source_root/'mismatch') if live else (E/'gate4f_forecast_consistency')
 a=rows(A/'gate4c_cases.csv');c=rows(C/'gate4f_cases.csv')
 trace=rows(C/'gate4f_dispatch_trace.csv');pairs=rows(C/'gate4f_paired_admissibility.csv')
 boundary=rows(E/'gate4g_boundary_audit/gate4g_boundary_transitions.csv')
 target=rows(E/'gate4h_targeted_check/gate4h_targeted_cases.csv')
 require(len(a)==36 and len(c)==36,'Each full campaign must have 36 case rows')
 require(len(trace)==sum(int(x['completed_steps']) for x in c),'Trace rows differ from executed interval count')
 # Two methodological tables are explicit protocol descriptions, not claimed as empirical results.
 table('Table_01_Declared_Model_Parameters',['Subsystem','Parameter','Prescribed value'],[
 ('PV','Nameplate and tilt','400 kW; 60 degrees'),('PV model','PR / albedo','0.82 / 0.20'),('Demand model','Assumed distribution losses','5 percent'),('Battery','Capacity / max power','400 kWh / 120 kW'),('Battery','SOC range / initial','0.20-0.90 / 0.50'),('Battery','Charge / discharge efficiency','0.95 / 0.95'),('Hydrogen','Tank capacity / initial','100 kg / 0 kg'),('Hydrogen','LHV','33.33 kWh/kg'),('Electrolyser','Power / efficiency','10-80 kW / 0.65'),('Fuel cell','Power / efficiency','5-60 kW / 0.55'),('Diesel','Power / linear fuel model','20-200 kW / 3 L/h + 0.22 L/kWh'),('Experiment','Step / window / horizon','1 h / 24 h / 12 h')], 'manuscript/ CURRENT_REVISED_MANUSCRIPT_SOURCE.tex and model source (declared modelling assumptions)',note='Protocol transcription; not a measured or simulation-derived table. Check units/complete values against manuscript Methods before insertion.')
 table('Table_02_Information_Protocol',['Stage','Planning information','Unavailable to decision'],[
 ('Before dispatch','Prior executed state; past forecast errors; reference lead-zero demand/PV','Unrevealed stressed demand/PV for current hour'),('Optimisation','12-hour receding horizon; policy-specific reserve and terminal rules','Future realised operating inputs'),('Paired diagnostics','Same request, same prior state, two separate plant input branches','No replanning using paired diagnostic output'),('After execution','Advance realised state; append observed history','No retrospective alteration of prior command')], 'src/experiments/gate4c_comparison.py;src/experiments/gate4f_forecast_consistency.py',note='Methodological description, not a statistical outcome.')
 # Combine the disposition totals and policy-specific completions in a single primary table.
 totals=[('Aligned (all)',len(a),sum(int(x['completed_steps'])==24 for x in a),sum(x['strict_pass']=='True' for x in a),sum(int(x['completed_steps'])<24 for x in a),sum(int(x['completed_steps']) for x in a)),('Mismatch (all)',len(c),sum(int(x['completed_steps'])==24 for x in c),sum(x['strict_pass']=='True' for x in c),sum(int(x['completed_steps'])<24 for x in c),sum(int(x['completed_steps']) for x in c))]
 for p in POL:
  subset=[x for x in c if x['policy']==p]
  totals.append(('Mismatch '+PN[p],len(subset),sum(int(x['completed_steps'])==24 for x in subset),sum(x['strict_pass']=='True' for x in subset),sum(int(x['completed_steps'])<24 for x in subset),sum(int(x['completed_steps']) for x in subset)))
 table('Table_03_Experiment_Disposition',['Campaign / policy','Runs','Complete (24h)','Strict accepted','Early stopped','Executed hours'],totals,'gate4c_comparison/gate4c_cases.csv;gate4f_forecast_consistency/gate4f_cases.csv',note='Completion and acceptance are distinct. Mismatch contains 18 other completed non-strict and 2 COMPLETE_TARGET_MISSED.')
 reliability=[]
 for stress in ST[1:]:
  for pol in POL:
   subset=[x for x in c if x['stress']==stress and x['policy']==pol]
   reliability.append((SN[stress],PN[pol],sum(int(x['completed_steps']) for x in subset),sum(int(x['completed_steps'])==24 for x in subset),sum(x['strict_pass']=='True' for x in subset),f"{sum(float(x['engineering_unserved_kwh']) for x in subset):.3f}",f"{sum(float(x['el_clipping_kwh']) for x in subset):.3f}"))
 table('Table_04_Stressed_Execution_Outcomes',['Condition','Policy','Executed h','Completed runs','Strict runs','Unserved (kWh)','EL clip (kWh)'],reliability,'gate4f_forecast_consistency/gate4f_cases.csv',note='Not controller rankings: aggregates include different execution durations; EL clipping is not demand shedding.')
 diag=[r for r in boundary if r['step_index']=='1223' and r['policy'] in ('fixed_2kg','adaptive_release')]
 require(len(diag)==2,'Missing electrolyser step-1223 evidence')
 drows=[]
 for r in diag:
  drows.append((PN[r['policy']],r['step_index'],f"{float(r['requested_el_kw']):.3f}",f"{float(r['forecast_p_el_kw']):.3f}",f"{float(r['actual_p_el_kw']):.3f}",f"{float(r['forecast_h2_residual_kg']):.6f}",f"{float(r['forecast_soc_residual']):.6f}"))
 table('Table_05_Electrolyser_Boundary_Diagnostic',['Policy','Step','EL req (kW)','EL ref exec (kW)','EL actual (kW)','H2 residual (kg)','SOC residual'],drows,'gate4g_boundary_audit/gate4g_boundary_transitions.csv',note='Rejected attempted transitions, not among the 858 certified trace rows.')
 fuels=[]
 for r in pairs:
  if r['all_three_strict']=='True':
   require(r['stress']=='nominal','Non-nominal strict matched fuel group')
   offset=r['offset'];p={x['policy']:x for x in c if x['stress']=='nominal' and x['offset']==offset}
   fuels.append((offset,f"{float(r['adaptive_minus_fixed_diesel_l']):.3f}",f"{float(r['adaptive_minus_deterministic_diesel_l']):.6f}",f"{float(p['fixed_2kg']['terminal_h2_kg']):.3f}",f"{float(p['adaptive_release']['terminal_h2_kg']):.3f}",f"{float(p['deterministic']['terminal_h2_kg']):.3f}"))
 require(len(fuels)==4,'Nominal matched group count not four')
 table('Table_06_Eligible_Nominal_Fuel_Comparisons',['Offset','ADAPT-FIX (L)','ADAPT-DET (L)','FIX H2 (kg)','ADAPT H2 (kg)','DET H2 (kg)'],sorted(fuels,key=lambda x:int(x[0])),'gate4f_forecast_consistency/gate4f_paired_admissibility.csv;gate4f_forecast_consistency/gate4f_cases.csv',note='Descriptive only; unequal terminal hydrogen inventories preclude energy-equivalent fuel inference.')
 table('Supplement_S1_Strict_By_Condition',['Condition','DET strict /4','FIX strict /4','ADAPT strict /4'],[(SN[s],*[f"{sum(x['stress']==s and x['policy']==p and x['strict_pass']=='True' for x in c)}/4" for p in POL]) for s in ST],'gate4f_forecast_consistency/gate4f_cases.csv',scope='supplementary')
 off=[]
 for r in target:
  if r['stress']=='load_plus_5pct' and r['offset']=='1200' and r['policy'] in ('fixed_2kg','adaptive_release'):
   off.append((PN[r['policy']],r['status'],r['completed_steps'],f"{float(r['engineering_unserved_kwh']):.3f}",f"{float(r['el_clipping_kwh']):.3f}",f"{float(r['terminal_h2_kg']):.3f}"))
 require(len(off)==2 and all(x[1]=='STOPPED_UNCERTIFIED' for x in off),'Reoptimisation record discrepancy')
 table('Supplement_S2_Forced_El_OFF_Check',['Policy','Status','Executed h','Unserved prefix (kWh)','EL clip prefix (kWh)','End H2 (kg)'],off,'gate4h_targeted_check/gate4h_targeted_cases.csv',scope='supplementary',note='Both targeted first-step electrolyser-OFF MILPs infeasible. Prefix values are 23 executed hours only.')
 # Figure 3: categorical dispositions assembled from case-record counts (not manually entered values).
 fig,ax=plt.subplots(figsize=(8.3,4.8));groups=[('Aligned input',a),('Forecast mismatch',c)]
 categories=[('Strict accepted',lambda r:r['strict_pass']=='True','#287668'),('Completed: other criteria missed',lambda r:int(r['completed_steps'])==24 and r['strict_pass']!='True' and r['status']!='COMPLETE_TARGET_MISSED','#8ba7b3'),('Completed: terminal target missed',lambda r:r['status']=='COMPLETE_TARGET_MISSED','#dbab62'),('Stopped uncertified',lambda r:int(r['completed_steps'])<24,'#ac5d5c')]
 bottom=[0,0]
 for label,check,color in categories:
  y=[sum(check(x) for x in rs) for _,rs in groups]
  ax.bar(range(2),y,bottom=bottom,color=color,width=.57,label=label)
  for i,val in enumerate(y):
   if val:ax.text(i,bottom[i]+val/2,str(val),ha='center',va='center',fontsize=11,fontweight='bold',color='white' if color in ['#287668','#ac5d5c'] else '#1f2937')
  bottom=[bottom[i]+y[i] for i in range(2)]
 require(bottom==[36,36],'Figure 3 stacked totals incorrect')
 ax.set_xticks([0,1],[x for x,_ in groups]);ax.set_ylim(0,39);ax.set_ylabel('Number of policy-specific runs');ax.set_title('24-hour campaign outcomes',weight='semibold',fontsize=12,pad=12);ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.16),ncol=2,fontsize=8);ax.spines[['top','right']].set_visible(False)
 figure(fig,'Figure_03_Experimental_Disposition','gate4c_comparison/gate4c_cases.csv;gate4f_forecast_consistency/gate4f_cases.csv','Exactly 36 runs in each campaign; strict vs completed vs early stop')
 # Figure 4: all executed transitions. Show rare nonzero deviations clearly,
 # with small faint near-zero markers and explicit condition-level counts.
 fig, axes = plt.subplots(2, 1, figsize=(7.7, 6.0), sharex=True)
 fig.subplots_adjust(left=0.16, right=0.97, bottom=0.13, top=0.95, hspace=0.29)
 colors = {'nominal': '#52677c', 'load_plus_5pct': '#be7846', 'pv_minus_5pct': '#277c7b'}
 panel_specs = [
  ('forecast_induced_soc_delta', 'Battery SOC difference', 'dimensionless', '(a)', 0.0125),
  ('forecast_induced_h2_delta_kg', 'Hydrogen inventory difference', 'kg', '(b)', 0.56),
 ]
 maxima = []
 for ax, (field, panel_title, unit, letter, reference_ceiling) in zip(axes, panel_specs):
  observed_max = 0.0
  for i, condition in enumerate(ST):
   subset = [row for row in trace if row['stress'] == condition]
   values = [abs(float(row[field])) for row in subset]
   require(all(math.isfinite(value) for value in values), f'Invalid {field} values')
   if values:
    observed_max = max(observed_max, max(values))
   # Jitter is deterministic, solely a cosmetic way of separating observations.
   # Near-zero values are shown faintly to make the informative deviations visible.
   xs = [i + 0.38 * (((k * 17) % 97) / 96 - 0.5) for k in range(len(values))]
   positive = [abs(value) > 1e-9 for value in values]
   for show_positive, opacity, marker_size in [(False, 0.14, 7), (True, 0.78, 17)]:
    xx = [x for x, flag in zip(xs, positive) if flag == show_positive]
    yy = [y for y, flag in zip(values, positive) if flag == show_positive]
    if xx:
     ax.scatter(xx, yy, s=marker_size, alpha=opacity,
                color=colors[condition], edgecolors='none', rasterized=True,
                zorder=3 if show_positive else 2)
  maxima.append(observed_max)
  upper = max(reference_ceiling, observed_max * 1.10)
  ax.set_ylim(-upper * .015, upper)
  ax.set_xlim(-.48, 2.48)
  ax.set_ylabel(f'Absolute difference ({unit})', fontsize=9)
  ax.text(0.0, 1.035, f'{letter}  {panel_title}',
          transform=ax.transAxes, ha='left', va='bottom', fontsize=10,
          fontweight='bold', color='#20303c')
  ax.grid(axis='y', color='#d9e1e5', lw=.7, alpha=.8)
  ax.set_axisbelow(True)
  ax.spines['top'].set_visible(False)
  ax.spines['right'].set_visible(False)
  ax.spines['left'].set_color('#86939c')
  ax.spines['bottom'].set_color('#86939c')
  ax.tick_params(axis='y', labelsize=8)
 # Display the number of transitions under each condition without presenting
 # the jittered horizontal coordinate as measured time.
 axes[1].set_xticks(range(3), [f'{SN[s]}\n(n={sum(r["stress"] == s for r in trace)})' for s in ST])
 axes[1].tick_params(axis='x', labelsize=9, length=0, pad=8)
 axes[1].set_xlabel('Realised operating condition', fontsize=9, labelpad=8)
 # Archived manuscript extrema are enforced only for the archived evidence.
 # Fresh local replays must not be made to look numerically identical to it.
 if not live:
  require(len(trace) == 858, 'Frozen Figure 4 must use 858 trace rows')
  require(abs(maxima[0] - 0.0113315) < 1e-6 and
          abs(maxima[1] - 0.529511) < 1e-6,
          'Archived Figure 4 extrema do not match reference evidence')
 figure(fig, 'Figure_04_Forecast_State_Deviations',
        'gate4f_forecast_consistency/gate4f_dispatch_trace.csv',
        f'{len(trace)} executed transitions, plotted individually; '
        'points near zero are faint to emphasise nonzero differences. '
        'Horizontal jitter is visual only. Rejected transitions excluded.')
 # Plain CSV extraction for exact archived trace data underlying Figure 4.
 table('Figure_04_Plot_Source',['Condition','Offset','Policy','Step','Absolute SOC deviation','Absolute H2 deviation (kg)'],[(r['stress'],r['offset'],r['policy'],r['step_index'],f"{abs(float(r['forecast_induced_soc_delta'])):.12g}",f"{abs(float(r['forecast_induced_h2_delta_kg'])):.12g}") for r in trace],'gate4f_forecast_consistency/gate4f_dispatch_trace.csv',scope='data',note=f'{len(trace)} individual executed rows from selected evidence; figure plot source, not a manuscript table.')
 # Source registry and verification receipt: clear provenance and limitations.
 reg={'status':'PASS','basis':('fresh local replay, not automatically equivalent to frozen Windows results' if live else 'immutable archived evidence (not cross-platform solver replay)'),'verification':validation,'experiment_directory':str(source_root.relative_to(R)) if live else None,'diagnostic_tables_basis':'archived historical evidence; not regenerated by this 72-run replay','main_tables':6,'supplementary_tables':2,'result_figures':2,'architectural_figures':'deliberately not generated; add externally and validate captions','figure_04':{'rows':len(trace),'max_abs_soc':maxima[0],'max_abs_h2_kg':maxima[1]},'evidence_files':{str(p.relative_to(R)):digest(p) for p in sorted(E.rglob('*')) if p.is_file()},'fresh_input_files':({str(p.relative_to(R)):digest(p) for p in sorted(source_root.rglob('*.csv'))} if live else {}),'outputs':manifest}
 (M/'publication_manifest.json').write_text(json.dumps(reg,indent=2)+'\n',encoding='utf8')
 print(f'PASS: 6 main tables, 2 supplementary tables, 2 figures; {len(trace)} plotted transitions; source manifest written.')

if __name__=='__main__':
    # PyCharm Run: regenerate from the most recent completed local experiment.
    # To generate from immutable historical evidence instead, run pipeline.py publish --source frozen.
    from scripts.pipeline import publish
    publish('latest')
