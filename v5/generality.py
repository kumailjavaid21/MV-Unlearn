from .experiment import run_tasks
from .factory import Spec

def run_lsc():
    tasks=[('NUS-WIDE-OBJ',seed,Spec(strategy,pipeline='LSC'),'lsc',[('random',.05),('random',.1)],True)
        for seed in range(3) for strategy in ('NONPRIVATE','PUBLIC')]
    return run_tasks(tasks)
