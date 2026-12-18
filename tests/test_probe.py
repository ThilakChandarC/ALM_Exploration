import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from alm_attn import INSTR, MEDIA, NUM_TYPES, OUT, SYS  # noqa: E402
from alm_attn.metrics import prefill_mean, response_metrics  # noqa: E402
from alm_attn.probe import AttentionProbe, attention_probs  # noqa: E402


@pytest.mark.parametrize("q_start,c,K", [(0, 7, 7), (9, 1, 10), (3, 4, 7)])
def test_attention_probs_is_causal_softmax(q_start, c, K):
    torch.manual_seed(0)
    q, k = torch.randn(4, c, 16), torch.randn(4, K, 16)
    s = q @ k.transpose(-1, -2) / 4
    s = s.masked_fill(torch.arange(K)[None, :] > torch.arange(q_start, q_start + c)[:, None], float("-inf"))
    torch.testing.assert_close(attention_probs(q, k, 0.25, q_start), s.softmax(-1))
    torch.testing.assert_close(attention_probs(q, k, 0.25, q_start, torch.ones(1, c, K, dtype=torch.bool)), s.softmax(-1))


def tiny_thinker(attn_impl):
    """A tiny random Qwen2.5-Omni Thinker (3 layers, 4 heads, 2 kv heads) for fast CPU tests."""
    from transformers import Qwen2_5OmniThinkerConfig, Qwen2_5OmniThinkerForConditionalGeneration

    rope = {"type": "default", "rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 3, 3]}
    cfg = Qwen2_5OmniThinkerConfig(
        text_config=dict(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                         use_sliding_window=False, rope_scaling=rope, rope_parameters=rope),
        audio_config=dict(d_model=32, encoder_layers=1, encoder_attention_heads=2, encoder_ffn_dim=64, output_dim=64,
                          num_mel_bins=16, max_source_positions=100, n_window=10),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                           fullatt_block_indexes=[0], patch_size=14, spatial_merge_size=2, temporal_patch_size=2),
        audio_token_index=120, image_token_index=121, video_token_index=122, audio_start_token_id=123,
        audio_end_token_id=124, vision_start_token_id=125, vision_end_token_id=126, vision_token_id=127,
        bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )
    for c in (cfg, cfg.text_config, cfg.audio_config, cfg.vision_config):
        c._attn_implementation = attn_impl
    torch.manual_seed(0)
    return Qwen2_5OmniThinkerForConditionalGeneration(cfg).eval()


def tiny_prompt():
    ids = torch.tensor([[10, 11, 12, 13] + list(range(30, 52)) + [14, 15, 16, 17, 18]])
    return ids, np.array([SYS] * 4 + [MEDIA] * 22 + [INSTR] * 5)


def test_probe_matches_eager_attention_and_keeps_generation():
    eager, sdpa = tiny_thinker("eager"), tiny_thinker("sdpa")
    sdpa.load_state_dict(eager.state_dict())
    ids, types = tiny_prompt()
    L0, kwargs = ids.shape[1], dict(max_new_tokens=6, do_sample=False, eos_token_id=None, pad_token_id=0)

    with torch.no_grad():
        reference = sdpa.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **kwargs)
        modules = sorted((m for m in sdpa.modules() if type(m).__name__ == "Qwen2_5OmniAttention"),
                         key=lambda m: m.layer_idx)
        probe = AttentionProbe(modules, n_bins=4, prefill_blocks=True, query_chunk=5)
        probe.install()
        probe.begin(types, 6)
        out = sdpa.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **kwargs)
        rec = probe.finish()
        rec["prompt_types"] = types
    assert torch.equal(out, reference), "the probe changed the generated tokens"
    n = out.shape[1] - L0
    assert rec["step_types"].shape == (n, 3, 4, NUM_TYPES)

    # Reference: the eager model's attention over prompt + generated tokens; row L0-1+i is the query of step i.
    with torch.no_grad():
        attentions = eager(input_ids=out, attention_mask=torch.ones_like(out), output_attentions=True).attentions
    onehot = np.eye(NUM_TYPES)[np.concatenate([types, np.full(n, OUT)])]
    for layer, att in enumerate(attentions):
        a = att[0].double().numpy()  # [H, S, S]
        rows = a[:, L0 - 1: L0 - 1 + n, :]
        np.testing.assert_allclose(rec["step_types"][:, layer], np.einsum("hns,st->nht", rows, onehot), atol=1e-5)
        np.testing.assert_allclose(rec["step_sink"][:, layer], rows[:, :, 0].T, atol=1e-5)
        expected_block = np.einsum("hqk,qa,kb->hab", a[:, :L0, :L0], onehot[:L0], onehot[:L0])
        np.testing.assert_allclose(rec["block"][layer], expected_block, atol=1e-4)

    m = response_metrics(rec)
    np.testing.assert_allclose(m["lambda"].sum(-1), n, atol=1e-4)  # attention of each step sums to 1
    np.testing.assert_allclose(m["lambda_norm"].sum(-1), 1.0, atol=1e-5)
    np.testing.assert_allclose(np.nansum(prefill_mean(rec, "block"), -1)[:, :, [SYS, MEDIA, INSTR]], 1.0, atol=1e-5)
