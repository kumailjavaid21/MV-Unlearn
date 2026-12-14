from ..v5.private import private_rng as previous

def private_rng(*parts):return previous('v6',*parts)

from .sampling import sample_indices
