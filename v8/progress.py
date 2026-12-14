"""Read-only progress for the sequential v8 compute queues."""
import json
from pathlib import Path
import time


OUT = Path(__file__).resolve().parents[1]/'results/v8'


def read_optional(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def count(path, pattern):
    return sum(1 for item in path.glob(pattern) if item.is_file())


def status():
    audit = read_optional(OUT/'E1/status.json') or {}
    state = dict(e1=audit.get('status'), e1_components=audit.get('component_comparisons'),
                 e1_short_cells=count(OUT/'E1/checkpoints_all_available', '*.csv'))
    e2 = OUT/'E2/checkpoints'
    e3 = OUT/'E3/checkpoints'
    state.update(e2_own_refit_cells=count(e2, '*_own_refit.csv'),
                 e2_baseline_started=count(e2, '*_original.csv')+count(e2,'*_fast.csv'),
                 e2_di_nonprivate_cells=count(e2, '*_nonprivate_di_timing.csv'),
                 e3_equivalence_cells=count(e3, 'equivalence_*.csv'),
                 e3_latency_cells=count(e3, 'latency_*.csv'),
                 e3_streams_started=count(e3, 'stream_*.csv'),
                 e3_batch_cells=count(e3, 'batch_*.csv'),
                 e3_memory_runs=count(OUT/'E3/memory_checkpoints','*.json')-count(OUT/'E3/memory_checkpoints','*_failure.json'),
                 e4_status=read_optional(OUT/'E4/status.json'),
                 compute_outcomes=read_optional(OUT/'compute_outcomes.json'),
                 final_outcomes=read_optional(OUT/'final_outcomes.json'))
    ordered = sorted((OUT.glob('*_run.log')), key=lambda path:path.stat().st_mtime, reverse=True)
    if ordered:
        path = ordered[0]
        block = path.read_bytes()[-4000:]
        encoding = 'utf-16-le' if b'\x00' in block[:200] else 'utf-8'
        state['latest_log'] = path.name
        state['seconds_since_log_write'] = round(time.time()-path.stat().st_mtime)
        entries = [line.strip() for line in block.decode(encoding,errors='replace').splitlines() if line.strip()]
        state['latest_line'] = entries[-1] if entries else None
    return state


if __name__ == '__main__':
    print(json.dumps(status(), ensure_ascii=True))
