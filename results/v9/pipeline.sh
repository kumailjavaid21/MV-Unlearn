#!/bin/sh
# Sequential remaining stages; each waits for the previous one.
cd /d/MAS_genAI
export PYTHONPATH=/d/MAS_genAI
L=mvunlearn/results/v9
until grep -q C_STAGE_EXIT $L/C_run.log; do sleep 30; done
for s in D E F1; do
  python -B -m mvunlearn.v9.run $s --workers 4 > $L/${s}_run.log 2>&1; echo ${s}_STAGE_EXIT $? >> $L/${s}_run.log
done
python -B -m mvunlearn.v9.f2_run > $L/F2_run.log 2>&1; echo F2_STAGE_EXIT $? >> $L/F2_run.log
echo PIPELINE_DONE >> $L/pipeline.log
