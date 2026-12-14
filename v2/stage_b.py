from pathlib import Path
import json
import shutil
import subprocess
import time
import numpy as np
import pandas as pd
from ..data.fetch_data import ROOT
from .prepare import health_table
from .reporting import markdown_table

def stage_b(output,manifest):
    output=Path(output); started=time.perf_counter()
    matlab=shutil.which('matlab')
    command='matlab -batch "run(\'matlab/run_rcagl_v2.m\')"'
    lines=['## Stage B: MATLAB check','',f'Rerun command from the project root: `{command}`.','']
    if matlab is None:
        reason='MATLAB is not on PATH. No search or installation attempted.'
        lines.append(reason); manifest['skipped'].append('Stage B: '+reason)
    else:
        # Execute the exact requested license expression, then distinguish installed
        # product availability: license('test') can return 1 for absent toolboxes.
        check=subprocess.run([matlab,'-batch',"disp(license('test','Statistics_Toolbox'))"],cwd=ROOT,capture_output=True,text=True)
        (output/'matlab_license_check.log').write_text(check.stdout+check.stderr,encoding='utf-8')
        installed=subprocess.run([matlab,'-batch',"fprintf('STATS_INSTALLED=%d\\n',~isempty(ver('stats'))); fprintf('STATS_LICENSE=%d\\n',license('test','Statistics_Toolbox'));"],
                                 cwd=ROOT,capture_output=True,text=True)
        text=installed.stdout+installed.stderr
        (output/'matlab_toolbox_check.log').write_text(text,encoding='utf-8')
        available='STATS_INSTALLED=1' in text and 'STATS_LICENSE=1' in text and installed.returncode==0
        repo=ROOT/'third_party/RCAGL'
        if repo.exists():
            commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
            manifest['rcagl_commit']=commit
            lines += [f'Existing reference commit: `{commit}`. Reference files are not edited.','']
        if not available:
            reason='Statistics and Machine Learning Toolbox is not installed/usable. The license test alone can report 1 even when the installed product is absent.'
            lines += ['RCAGL comparison skipped: '+reason,'','See matlab_license_check.log and matlab_toolbox_check.log. No scores or RCAGL base-health rows are invented.']
            manifest['skipped'].append('Stage B: '+reason)
        elif not repo.exists():
            reason='The previously cloned RCAGL directory is absent; no new reference source was downloaded.'
            lines.append(reason); manifest['skipped'].append('Stage B: '+reason)
        else:
            if subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True).strip():
                raise RuntimeError('RCAGL reference source has modifications')
            with (output/'rcagl_run.log').open('w',encoding='utf-8') as log:
                result=subprocess.run([matlab,'-batch',"run('matlab/run_rcagl_v2.m')"],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                reason='RCAGL execution failed; see rcagl_run.log. No baseline comparison is claimed.'
                lines.append(reason); manifest['skipped'].append('Stage B: '+reason)
            else:
                reference=pd.read_csv(output/'rcagl_baseline.csv'); assert len(reference)==20
                base=pd.read_csv(output/'base_health.csv')
                if 'RCAGL' not in set(base.model):
                    extra=[]
                    for r in reference.itertuples():
                        extra.append(dict(dataset=r.dataset,seed=r.seed,model='RCAGL',acc=r.acc,nmi=r.nmi,ari=r.ari,
                                          chosen_m=np.nan,effective_clusters=r.effective_clusters,max_membership=np.nan,
                                          converged=r.converged,iterations=r.iterations,final_objective=r.final_objective,
                                          seconds=r.seconds,n_train=r.n_train,reduced_dims='',fuzzifier_qualified=True,view_weights=''))
                    base=pd.concat([base,pd.DataFrame(extra)],ignore_index=True); base.to_csv(output/'base_health.csv',index=False)
                table=health_table(base); table.to_csv(output/'base_health_summary.csv',index=False)
                lines += ['RCAGL used the identical saved preprocessed training matrices and split indices from jobs/*/preprocessed.mat. Its internal mapstd remains part of the unchanged reference algorithm. The demo grid (anchors c,2c,3c; lambda 1,100,1000,1e6) is preserved; best ACC is selected as in the demo. This is label-based tuning and is disclosed. Every trial is retained in rcagl_grid.csv.','',
                          'The reference resets its RNG to 12 internally, limiting independent seed variation. R2024b graph compatibility is supplied by our wrapper, outside third_party.','',markdown_table(table)]
    lines += ['',f'Stage B check wall clock: {time.perf_counter()-started:.3f} seconds.','']
    (output/'STAGE_B.md').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines),flush=True)
