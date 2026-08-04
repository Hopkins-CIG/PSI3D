"""
Stochastic set cover for batch reconstruction with guaranteed r-coverage.
Based on greedy multicover algorithm with randomization for diversity.
"""
import numpy as np

def calculate_set_cover_indexes(batch_size, total_slices, num_batches, min_coverage=2, seed=None):
    """
    Calculate stochastic set cover reconstruction indexes ensuring r-cover.

    Args:
        batch_size: Number of slices per batch (B)
        total_slices: Total number of slices (N)
        num_batches: Target number of batches (K)
        min_coverage: Minimum times each slice must be covered (r)
        seed: Random seed for reproducibility

    Returns:
        List of (start, end) tuples for each batch
    """
    rng = np.random.RandomState(seed)
    N, B, K, r = total_slices, batch_size, num_batches, min_coverage
    S = max(N - B + 1, 1)

    deficits = np.full(N, r, dtype=int)
    windows = []

    while deficits.sum() > 0:

        gains = np.array([deficits[s:min(s+B, N)].clip(0).sum() for s in range(S)])
        best_gain = gains.max()
        candidates = np.where(gains == best_gain)[0]
        pick = rng.choice(candidates)

        windows.append(pick)
        deficits[pick:min(pick+B, N)] = np.maximum(0, deficits[pick:min(pick+B, N)] - 1)

    while len(windows) < K:
        windows.append(rng.randint(0, S))

    if len(windows) > K:
        coverage = np.zeros(N, dtype=int)
        for s in windows:
            coverage[s:min(s+B, N)] += 1

        indices = list(range(len(windows)))
        rng.shuffle(indices)
        kept = [True] * len(windows)

        for idx in indices:
            if sum(kept) <= K:
                break
            s = windows[idx]

            if all(coverage[i] > r or i < s or i >= min(s+B, N) for i in range(N)):
                coverage[s:min(s+B, N)] -= 1
                kept[idx] = False

        windows = [w for w, k in zip(windows, kept) if k]

    rng.shuffle(windows)

    return [(s, min(s + B - 1, N - 1)) for s in windows]

