# Attention(Q, K, V) = softmax( QK^T / sqrt(d_k) ) · V

import numpy as np


def scaled_dot_product_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    d_k = Q.shape[-1]

    scores = Q @ K.swapaxes(-2, -1)

    # divide por sqrt(d_k) para evitar que o softmax sature em dimensões altas
    scores = scores / np.sqrt(d_k)

    # posições mascaradas recebem -inf → peso zero após softmax
    if mask is not None:
        scores = np.where(mask, -np.inf, scores)

    attention_weights = _softmax(scores, axis=-1)
    output = attention_weights @ V

    return output, attention_weights


# subtrai o máximo por linha antes de exponenciar (estabilidade numérica)
def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e_x / e_x.sum(axis=axis, keepdims=True)


class SelfAttention:
    # W_q, W_k, W_v podem ser substituídos por pesos treinados após a criação

    def __init__(self, d_model: int, d_k: int, d_v: int, seed: int = 42) -> None:
        self.d_model = d_model
        self.d_k = d_k
        self.d_v = d_v

        rng = np.random.default_rng(seed)
        # Xavier: mantém variância ~1 independente do tamanho das camadas
        scale_qk = np.sqrt(2.0 / (d_model + d_k))
        scale_v  = np.sqrt(2.0 / (d_model + d_v))

        self.W_q: np.ndarray = rng.normal(0, scale_qk, (d_model, d_k))
        self.W_k: np.ndarray = rng.normal(0, scale_qk, (d_model, d_k))
        self.W_v: np.ndarray = rng.normal(0, scale_v,  (d_model, d_v))

    def forward(
        self,
        X: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        Q = X @ self.W_q
        K = X @ self.W_k
        V = X @ self.W_v

        return scaled_dot_product_attention(Q, K, V, mask=mask)
