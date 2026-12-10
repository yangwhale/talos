# Usage (inside an image with MaxText deps + the branch source on PYTHONPATH):
#   PYTHONPATH=<maxtext>/src python3 pack_test.py   (expects the upstream test module under <maxtext>/tests; edit sys.path below)
"""Packed-vs-separate self-consistency for the Qwen3.8 m3 model (mini, CPU, float32).
Logits of a document inside a packed row must equal the logits of the same document run alone."""

import sys

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

sys.path.insert(0, "/w/tests/unit/m3/qwen3_8_flash_next")
import modeling_qwen3_8_flash_next_test as T
from maxtext.m3.models.qwen3_8_flash_next import modeling_qwen3_8_flash_next as M

jax.config.update("jax_default_matmul_precision", "highest")


def run(kernel, end_with_eos, layers=4):
    cfg = T._create_mini_config(
        num_layers=layers,
        mtp_num_layers=0,
        use_ple_layer=True,
        ple_layer_id=1,
        ple_embed_dim=64,
        ngram_size=3,
        make_ngram_vocab_size_divisible_by=4,
        ple_conv_kernel_size=4,
        qsa_attention_kernel=kernel,
    )
    model = M.Qwen3_8FlashNextModel(cfg, rngs=nnx.Rngs(params=0))
    # non-zero PLE conv so the short conv matters
    ples = [m for _, m in nnx.iter_graph(model) if isinstance(m, M.Qwen3_8PLELayer)]
    assert ples, "no PLE layer"
    for p in ples:
        p.conv1d.kernel[...] = 0.1 * jax.random.normal(jax.random.key(1), p.conv1d.kernel[...].shape)
    rng = np.random.default_rng(0)
    la, lb = 44, 52
    a = rng.integers(0, 120, la)
    b = rng.integers(0, 120, lb)
    if end_with_eos:
        a[-1] = 127
    else:
        a[-1] = 125  # a non-PLE-eos end token (like <|im_end|> vs <|endoftext|>)
    tok = jnp.array(np.concatenate([a, b])[None], jnp.int32)
    seg = jnp.array(np.concatenate([np.full(la, 1), np.full(lb, 2)])[None], jnp.int32)
    pos = jnp.array(np.concatenate([np.arange(la), np.arange(lb)])[None], jnp.int32)
    packed = np.asarray(model(tok, pos, seg))
    alone_b = np.asarray(model(jnp.array(b[None], jnp.int32), jnp.arange(lb)[None], jnp.ones((1, lb), jnp.int32)))
    alone_a = np.asarray(model(jnp.array(a[None], jnp.int32), jnp.arange(la)[None], jnp.ones((1, la), jnp.int32)))
    da = np.max(np.abs(packed[0, :la] - alone_a[0]))
    db = np.max(np.abs(packed[0, la:] - alone_b[0]))
    dbt = np.abs(packed[0, la:] - alone_b[0]).max(-1)
    bad = np.nonzero(dbt > 1e-4)[0]
    print(
        f"kernel={kernel:5s} docA_ends_with_ple_eos={end_with_eos!s:5s}  max|diff| docA={da:.2e} docB={db:.2e}  docB positions off: {bad[:8].tolist()}{'...' if len(bad) > 8 else ''}"
    )


for k in ("dense",):
    for e in (True, False):
        run(k, e)
