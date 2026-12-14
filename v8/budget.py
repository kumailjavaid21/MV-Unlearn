"""Compute budget for the staged, checkpointed v8 run."""
from contextlib import contextmanager
import json
import os
from threading import Timer
import time

from .protection import OUTPUT


DEFAULT_LIMIT_SECONDS = 12 * 60 * 60
DEADLINE = None


class BudgetReached(RuntimeError):
    pass


def limit_seconds():
    authorization = OUTPUT / 'budget_authorization.json'
    if not authorization.is_file():
        return DEFAULT_LIMIT_SECONDS
    return int(json.loads(authorization.read_text(encoding='utf-8'))['total_compute_limit_seconds'])


def check(reserve_seconds=120):
    if DEADLINE is not None and time.monotonic() + reserve_seconds >= DEADLINE:
        raise BudgetReached(f'The {limit_seconds() / 3600:g}-hour compute limit leaves insufficient time for the next measured call')


def deadline():
    if DEADLINE is None:
        raise RuntimeError('No active v8 budget')
    return DEADLINE


@contextmanager
def account(phase):
    global DEADLINE
    path = OUTPUT / 'compute_accounting.json'
    records = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else []
    audit = OUTPUT / 'E1/status.json'
    if audit.is_file() and not any(item['phase'] == 'E1' for item in records):
        first = json.loads(audit.read_text(encoding='utf-8'))
        records.append(dict(phase='E1', elapsed_seconds=first['seconds'], outcome=first['status']))
    total = sum(item['elapsed_seconds'] for item in records)
    start = time.monotonic()
    limit = limit_seconds()
    DEADLINE = start + max(0, limit - total)
    result = 'completed'

    def record(outcome):
        entries = records + [dict(phase=phase, elapsed_seconds=time.monotonic() - start,
                                  outcome=outcome, total_compute_limit_seconds=limit)]
        path.write_text(json.dumps(entries, indent=2), encoding='utf-8')

    def halt_long_call():
        # A single native numerical call can outlast the between-call budget check.
        print(f'{phase} reached the compute cutoff during its current call', flush=True)
        record('budget_reached_in_call')
        os._exit(2)

    reserve = 5 if phase == 'F' else 120
    cutoff = DEADLINE - time.monotonic() - (0 if phase == 'F' else 60)
    watchdog = Timer(max(0, cutoff), halt_long_call)
    watchdog.daemon = True
    try:
        check(reserve)
        watchdog.start()
        yield
    except BaseException as error:
        result = 'budget_reached' if isinstance(error, BudgetReached) else f'error: {type(error).__name__}'
        raise
    finally:
        watchdog.cancel()
        record(result)
        DEADLINE = None
