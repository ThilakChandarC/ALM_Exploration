"""Read the attention scores of the Thinker's 36 decoder layers while the model generates.

The model runs with PyTorch's SDPA attention, which does not return attention scores. ``install()`` wraps the
SDPA function: the wrapper first calls the original (so the model output is unchanged), then recomputes
softmax(Q K^T * scale + mask) for the rows it needs and immediately sums them per token type.

Saved per sample (L layers, H heads, T = 5 token types, B position bins, n generated tokens):
  step_types [n, L, H, T]   attention of the query that produces output token i to each token type
                            (i = 0 is the last prompt token, i >= 1 are the generated tokens)
  step_sink  [n, L, H]      attention of that query to position 0 (attention sink)
  bins_sum   [L, H, B]      attention to the media tokens, split into B equal position bins, summed over steps
  block      [L, H, T, T]   prefill only: attention mass from all queries of type t_q to all keys of type t_k
  block_bins [L, H, T, B]   prefill only: same, with the media keys split into B position bins
"""

import numpy as np
import torch

from . import MEDIA, NUM_TYPES, OUT


def attention_probs(q, k, scale, q_start, mask=None):
    """Causal softmax attention in float32. q: [H, c, D] (queries at positions q_start..q_start+c-1),
    k: [H, K, D]; mask: optional extra mask (bool = allowed, float = added to the scores)."""
    scores = q.float() @ k.float().transpose(-1, -2) * scale  # [H, c, K]
    q_pos = torch.arange(q_start, q_start + q.shape[1], device=q.device)
    allowed = torch.arange(k.shape[1], device=q.device)[None, :] <= q_pos[:, None]
    if mask is not None:
        if mask.dtype == torch.bool:
            allowed = allowed & mask
        else:
            scores = scores + mask.float()
    return scores.masked_fill(~allowed, float("-inf")).softmax(-1)


class AttentionProbe:
    def __init__(self, attn_modules, n_bins=20, prefill_blocks=True, query_chunk=256):
        self.layer_of = {id(m): m.layer_idx for m in attn_modules}  # only the LLM decoder layers, not the encoders
        self.num_layers = len(attn_modules)
        self.num_heads = attn_modules[0].config.num_attention_heads
        self.device = next(attn_modules[0].parameters()).device
        self.n_bins, self.prefill_blocks, self.query_chunk = n_bins, prefill_blocks, query_chunk
        self.active = False

    def install(self):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        original = ALL_ATTENTION_FUNCTIONS["sdpa"]

        def sdpa_with_probe(module, query, key, value, attention_mask, *args, **kwargs):
            out = original(module, query, key, value, attention_mask, *args, **kwargs)
            if self.active and id(module) in self.layer_of:
                with torch.no_grad():
                    self._record(self.layer_of[id(module)], query, key, attention_mask, kwargs.get("scaling"))
            return out

        ALL_ATTENTION_FUNCTIONS["sdpa"] = sdpa_with_probe

    def begin(self, prompt_types, max_new_tokens):
        """Start recording one sample. prompt_types: token type of every prompt position."""
        L, H, T, B, S = self.num_layers, self.num_heads, NUM_TYPES, self.n_bins, max_new_tokens
        zeros = lambda *shape: torch.zeros(*shape, device=self.device)  # noqa: E731
        all_types = np.concatenate([prompt_types, np.full(S + 1, OUT)])  # generated tokens are "output"
        self.type_onehot = torch.eye(T, device=self.device)[torch.as_tensor(all_types, device=self.device)]  # [pos, T]
        media_pos = np.flatnonzero(prompt_types == MEDIA)
        self.media_pos = torch.as_tensor(media_pos, device=self.device)
        self.bin_onehot = torch.eye(B, device=self.device)[torch.as_tensor(np.arange(len(media_pos)) * B // len(media_pos), device=self.device)]
        self.step_types, self.step_sink = zeros(S, L, H, T), zeros(S, L, H)
        self.bins_sum, self.block, self.block_bins = zeros(L, H, B), zeros(L, H, T, T), zeros(L, H, T, B)
        self.steps = [0] * L
        self.max_steps = S
        self.nonfinite = False
        self.active = True

    def finish(self):
        """Stop recording and return numpy arrays for this sample."""
        self.active = False
        n = self.steps[0]
        assert all(s == n for s in self.steps), f"layers recorded different numbers of steps: {self.steps}"
        rec = {"step_types": self.step_types[:n], "step_sink": self.step_sink[:n], "bins_sum": self.bins_sum}
        if self.prefill_blocks:
            rec.update(block=self.block, block_bins=self.block_bins)
        rec = {k: v.cpu().numpy() for k, v in rec.items()}
        rec["nonfinite"] = self.nonfinite
        return rec

    def _record(self, layer, query, key, mask, scale):
        q, k = query[0], key[0]  # batch size 1: [H, Q, D], [H_kv, K, D]
        k = k.repeat_interleave(q.shape[0] // k.shape[0], dim=0)  # grouped-query attention: share each kv head
        Q, K = q.shape[1], k.shape[1]
        first = K - Q  # absolute position of the first query (0 in prefill, cache length when decoding)
        scale = scale if scale is not None else q.shape[-1] ** -0.5
        prefill = Q > 1 and self.prefill_blocks
        starts = range(0, Q, self.query_chunk) if prefill else [Q - 1]  # decoding/no blocks: only the last query

        for r0 in starts:
            r1 = min(r0 + self.query_chunk, Q) if prefill else Q
            m = None if mask is None else mask[0, :, r0:r1, :K]
            p = attention_probs(q[:, r0:r1], k, scale, first + r0, m)  # [H, c, K]
            by_type = p @ self.type_onehot[:K]  # [H, c, T]
            by_bin = p[..., self.media_pos] @ self.bin_onehot  # [H, c, B]
            self.nonfinite |= not bool(torch.isfinite(by_type).all())
            if prefill:
                q_types = self.type_onehot[first + r0: first + r1]  # [c, T]
                self.block[layer] += torch.einsum("hct,cq->hqt", by_type, q_types)
                self.block_bins[layer] += torch.einsum("hcb,cq->hqb", by_bin, q_types)
            if r1 == Q:  # the last query row produces the next output token
                step = self.steps[layer]
                if step < self.max_steps:
                    self.step_types[step, layer] = by_type[:, -1]
                    self.step_sink[step, layer] = p[:, -1, 0]
                    self.bins_sum[layer] += by_bin[:, -1]
                self.steps[layer] = step + 1
