"""Only fitting and deletion services import this module, never attack code."""
import numpy as np
from ..v3.private_noise import noise_seed
from ..v3.protocol import OUTPUT as PRIVATE_OUTPUT
from .sampling import sample_indices,replacement,delete_indices

def private_rng(*scope):return np.random.default_rng(noise_seed(('v5',*scope),output=PRIVATE_OUTPUT))

