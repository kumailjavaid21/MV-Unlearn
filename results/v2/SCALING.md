## Scaling check

Largest available dataset: OutdoorScene. Training sizes: [500, 1000, 2000, 2150]. Five seeds, 5% random deletion; 120 timing rows.

Preprocessing and m use the original 80% training fit and are frozen. Subsets are seeded and nested. The anchor count is min(200,floor(n/5)) for each training size, then held fixed within that deletion comparison. STAT uses T=3; ANCHOR uses L=1 and L=3. scaling_results.csv retains speed-up denominators for both fresh and matched retraining. scaling.png uses the matched denominator.
