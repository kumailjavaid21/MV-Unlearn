from .factory import Spec
from .experiment import run_tasks
from .protocol import seeds

def run_lsc(available):
    tasks=[]
    for name in ('Handwritten','OutdoorScene','MNIST-10k','NUS-WIDE-26K','Reuters'):
        if name not in available:continue
        for seed in seeds(name):
            for alpha in ((.1,1.,10.) if name in ('Handwritten','NUS-WIDE-26K') else (1.,)):
                for strategy in ('NONPRIVATE','PUBLIC'):
                    tasks.append((name,seed,50,.2,False,Spec(strategy,pipeline='LSC',alpha=alpha),'lsc',
                        [('random',.05),('random',.1)],True))
    return run_tasks(tasks)
