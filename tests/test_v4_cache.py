from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import pickle
import time
from pathlib import Path
from mvunlearn.v4.cache import cache_lock

def increment_cache(path):
    path=Path(path)
    with cache_lock(path):
        value=pickle.loads(path.read_bytes()) if path.exists() else 0
        # Deliberately expose a partial write: readers must wait for the lock.
        with path.open('wb') as stream:
            stream.flush();time.sleep(.02);pickle.dump(value+1,stream)
    return value+1

def test_concurrent_cache_readers_never_observe_partial_writes(tmp_path):
    path=tmp_path/'shared.pkl'
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as workers:
        values=list(workers.map(increment_cache,[str(path)]*8))
    assert sorted(values)==list(range(1,9))
    assert pickle.loads(path.read_bytes())==8
    assert Path(str(path)+'.lock').exists()
