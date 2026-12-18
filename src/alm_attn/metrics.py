"""FastV metrics for one response with n generated tokens (layer j, token type t):

    alpha^{i,j}_t  attention of the query producing output token i to all tokens of type t
    lambda^j_t   = sum_i alpha^{i,j}_t            total attention allocation
    epsilon^j_t  = sum_i alpha^{i,j}_t / |t|      attention efficiency (|t| = number of tokens of type t)

Values are computed per head and then averaged over heads. For "output", |t| grows while decoding, so the number
of visible output tokens at each step is used. The *_norm versions divide by n, so responses of different
lengths can be compared.
"""

import numpy as np

from . import NUM_TYPES, OUT


def type_counts(prompt_types):
    return np.bincount(prompt_types, minlength=NUM_TYPES).astype(float)


def response_metrics(rec):
    st = rec["step_types"].astype(float)  # [n, L, H, T]
    n = len(st)
    sizes = np.tile(type_counts(rec["prompt_types"]), (n, 1))  # [n, T] number of keys of each type at each step
    sizes[:, OUT] = np.arange(n)  # step i sees i output tokens
    with np.errstate(divide="ignore", invalid="ignore"):
        per_token = st / sizes[:, None, None, :]
    valid = np.broadcast_to(sizes[:, None, None, :] > 0, st.shape)
    lam_h = st.sum(0)  # [L, H, T]
    eps_h = np.where(valid.any(0), np.where(valid, per_token, 0).sum(0), np.nan)  # NaN for types with no tokens
    return {
        "lambda": lam_h.mean(1), "epsilon": eps_h.mean(1),
        "lambda_norm": lam_h.mean(1) / n, "epsilon_norm": eps_h.mean(1) / n,
        "lambda_head": lam_h, "epsilon_head": eps_h, "lambda_head_norm": lam_h / n,
        "first_step_alpha": st[0].mean(1),  # [L, T] query that produces the first output token
        "sink": rec["step_sink"].mean(axis=(0, 2)),  # [L] attention to position 0
        "bins": rec["bins_sum"].mean(1) / n,  # [L, B] attention to the media position bins, per step
    }


def prefill_mean(rec, key):
    """block / block_bins divided by the number of queries of each type -> mean attention per query."""
    if key not in rec:
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        return rec[key] / type_counts(rec["prompt_types"])[None, None, :, None]
