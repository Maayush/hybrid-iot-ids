import numpy as np

def compute_stats(arr):
    if len(arr) == 0:
        return [0]*6
    return [
        np.mean(arr),
        np.std(arr),
        np.min(arr),
        np.max(arr),
        np.median(arr),
        np.percentile(arr, 75)
    ]

def extract_115_features(flow_packets):
    lengths = np.array([p["len"] for p in flow_packets])
    times = np.array([p["time"] for p in flow_packets])

    if len(times) > 1:
        inter_arrival = np.diff(times)
    else:
        inter_arrival = np.array([0])

    features = []

    # GLOBAL stats
    features += compute_stats(lengths)
    features += compute_stats(inter_arrival)

    # WINDOW stats (multi-scale like N-BaIoT)
    windows = [10, 20, 50, 100]

    for w in windows:
        subset_len = lengths[-w:] if len(lengths) >= w else lengths
        subset_time = inter_arrival[-w:] if len(inter_arrival) >= w else inter_arrival

        features += compute_stats(subset_len)
        features += compute_stats(subset_time)

    # RATE features
    duration = times[-1] - times[0] if len(times) > 1 else 1

    features += [
        len(lengths) / duration,   # packet rate
        np.sum(lengths) / duration # byte rate
    ]

    # PROTOCOL DISTRIBUTION (dummy placeholder)
    features += [0, 0, 0]  # TCP, UDP, OTHER

    # PAD to 115
    if len(features) < 115:
        features += [0] * (115 - len(features))

    return np.array(features[:115])