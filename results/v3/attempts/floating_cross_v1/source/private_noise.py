"""Private mechanism randomness. Attack/scoring code must not import this module."""
from functools import lru_cache
from pathlib import Path
import hashlib
import hmac
import os
from .protocol import OUTPUT

def initialise(output=OUTPUT):
    directory=Path(output)/'private'; directory.mkdir(parents=True,exist_ok=True)
    path=directory/'master_seed.bin'
    if not path.exists():
        with path.open('xb') as f: f.write(os.urandom(32))
    return hashlib.sha256(path.read_bytes()).hexdigest()

@lru_cache(maxsize=4)
def _master(output): return (Path(output)/'private/master_seed.bin').read_bytes()

def noise_seed(scope,output=OUTPUT):
    value=hmac.new(_master(str(output)),str(scope).encode('utf-8'),hashlib.sha256).digest()
    return int.from_bytes(value[:16],'little')
