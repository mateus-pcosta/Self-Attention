import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from attention import scaled_dot_product_attention, SelfAttention


# Q = K = V com vetores ortogonais — cada token deve atender mais a si mesmo
def simple_qkv():
    Q = np.array([[1.0, 0.0],
                  [0.0, 1.0],
                  [1.0, 1.0]])
    K = Q.copy()
    V = Q.copy()
    return Q, K, V


def test_output_shape_2d():
    Q, K, V = simple_qkv()
    out, weights = scaled_dot_product_attention(Q, K, V)
    assert out.shape == (3, 2)
    assert weights.shape == (3, 3)


# d_v pode diferir de d_k; output deve refletir d_v, não d_k
def test_output_shape_batched():
    batch = 4
    Q = np.random.randn(batch, 5, 8)
    K = np.random.randn(batch, 5, 8)
    V = np.random.randn(batch, 5, 16)
    out, weights = scaled_dot_product_attention(Q, K, V)
    assert out.shape == (batch, 5, 16)
    assert weights.shape == (batch, 5, 5)


def test_attention_weights_sum_to_one():
    Q, K, V = simple_qkv()
    _, weights = scaled_dot_product_attention(Q, K, V)
    np.testing.assert_allclose(weights.sum(axis=-1), np.ones(3), atol=1e-6)


# sem escala o softmax satura em d_k alto → entropia dos pesos cai
def test_scaling_reduces_scores():
    rng = np.random.default_rng(0)
    d_k = 64
    Q = rng.normal(size=(1, 10, d_k))
    K = rng.normal(size=(1, 10, d_k))
    V = rng.normal(size=(1, 10, d_k))

    _, w_scaled = scaled_dot_product_attention(Q, K, V)

    scores_raw = Q @ K.swapaxes(-2, -1)
    e = np.exp(scores_raw - scores_raw.max(axis=-1, keepdims=True))
    w_unscaled = e / e.sum(axis=-1, keepdims=True)

    entropy_scaled   = -np.sum(w_scaled   * np.log(w_scaled   + 1e-9), axis=-1).mean()
    entropy_unscaled = -np.sum(w_unscaled * np.log(w_unscaled + 1e-9), axis=-1).mean()

    assert entropy_scaled > entropy_unscaled


# valores calculados à mão: Q=K=V=I₂, scores/√2 → softmax → output
def test_numeric_example():
    Q = np.array([[1.0, 0.0], [0.0, 1.0]])
    K = Q.copy()
    V = Q.copy()

    out, weights = scaled_dot_product_attention(Q, K, V)

    a = np.exp(1 / np.sqrt(2))
    expected = np.array([[a / (a + 1), 1 / (a + 1)],
                         [1 / (a + 1), a / (a + 1)]])

    np.testing.assert_allclose(weights, expected, atol=1e-6)
    # com V = identidade a saída coincide com os pesos
    np.testing.assert_allclose(out, expected, atol=1e-6)


# triu(k=1) bloqueia posições futuras; pesos correspondentes devem ser zero
def test_causal_mask():
    seq_len, d_k = 4, 4
    rng = np.random.default_rng(1)
    Q = rng.normal(size=(seq_len, d_k))
    K = rng.normal(size=(seq_len, d_k))
    V = rng.normal(size=(seq_len, d_k))

    mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
    _, weights = scaled_dot_product_attention(Q, K, V, mask=mask)

    upper = weights[np.triu_indices(seq_len, k=1)]
    np.testing.assert_allclose(upper, np.zeros_like(upper), atol=1e-6)


def test_self_attention_output_shape():
    seq_len, d_model, d_k, d_v = 6, 8, 4, 4
    layer = SelfAttention(d_model=d_model, d_k=d_k, d_v=d_v, seed=0)
    X = np.random.randn(seq_len, d_model)
    out, weights = layer.forward(X)
    assert out.shape == (seq_len, d_v)
    assert weights.shape == (seq_len, seq_len)


def test_self_attention_weights_sum_to_one():
    layer = SelfAttention(d_model=8, d_k=4, d_v=4, seed=7)
    X = np.random.randn(5, 8)
    _, weights = layer.forward(X)
    np.testing.assert_allclose(weights.sum(axis=-1), np.ones(5), atol=1e-6)


if __name__ == "__main__":
    tests = [
        test_output_shape_2d,
        test_output_shape_batched,
        test_attention_weights_sum_to_one,
        test_scaling_reduces_scores,
        test_numeric_example,
        test_causal_mask,
        test_self_attention_output_shape,
        test_self_attention_weights_sum_to_one,
    ]

    passed = 0
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASSOU  {t.__name__}")
            passed += 1
        except Exception as exc:
            print(f"  FALHOU  {t.__name__}: {exc}")
            failed += 1

    print(f"\n{passed} passou(aram), {failed} falhou(aram).")
    sys.exit(0 if failed == 0 else 1)
