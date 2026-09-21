#!/usr/bin/env python3

# Reservoir Sampling (Algorithm R)
# https://en.wikipedia.org/wiki/Reservoir_sampling

import random


def reservoir_sampling(stream: list, k: int) -> list:
    """
    Sample k items uniformly at random from a stream of unknown length,
    using O(k) extra space.

    Args:
        stream: iterable of items (may be larger than memory).
        k: number of items to sample.

    Returns:
        A list of k sampled items.
    """
    samples = []
    for i, value in enumerate(stream):
        if i < k:
            samples.append(value)
        else:
            idx = random.randint(0, i)
            if idx < k:
                samples[idx] = value
    return samples
