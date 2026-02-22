# Scaled Dot-Product Attention

Implementação do mecanismo de **Self-Attention** com **Scaled Dot-Product Attention** conforme descrito no paper [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017).

Feita com **NumPy**.

---

## O que é e para que serve

Em modelos de linguagem e visão baseados em Transformers, cada elemento de uma sequência precisa "decidir" quanta atenção dar aos demais. O mecanismo de **Self-Attention** faz isso projetando cada token em três vetores — Query, Key e Value — e calculando o quanto cada Query "combina" com cada Key via produto escalar.

O resultado é uma representação contextualizada: em vez de processar cada token de forma isolada, o modelo consegue, em uma única operação matricial, capturar dependências entre qualquer par de posições da sequência, independentemente da distância entre elas.

**Q, K e V na prática:**

| Vetor | Papel intuitivo |
|-------|----------------|
| Query (Q) | "O que este token está procurando?" |
| Key (K) | "O que este token tem a oferecer?" |
| Value (V) | "Qual informação este token carrega de fato?" |

O score entre dois tokens é `Q · Kᵀ`. Após a normalização e o softmax, esses scores viram pesos que ponderam os Values — produzindo uma nova representação de cada token enriquecida pelo contexto da sequência inteira.

Esse mecanismo é o núcleo de arquiteturas como **BERT**, **GPT** e **Vision Transformers (ViT)**.

---

## Estrutura do Repositório

```
Scaled_Dot-Product/
├── attention/
│   ├── __init__.py                 # Exporta a função e a classe principais
│   └── scaled_dot_product.py       # Implementação central
├── tests/
│   ├── __init__.py
│   └── test_attention.py           # Testes numéricos e de shape
├── README.md
└── requirements.txt
```

---

## Como Rodar

### 1. Instalar dependências

```bash
pip install -r requirements.txt
```

### 2. Executar os testes

Com **pytest** (recomendado):

```bash
python -m pytest tests/ -v
```

Ou diretamente, sem pytest:

```bash
python tests/test_attention.py
```

### 3. Usar a implementação no seu código

```python
import numpy as np
from attention import scaled_dot_product_attention, SelfAttention

# --- Função standalone ---
Q = np.random.randn(5, 64)   # 5 tokens, d_k = 64
K = np.random.randn(5, 64)
V = np.random.randn(5, 64)

output, weights = scaled_dot_product_attention(Q, K, V)
print(output.shape)   # (5, 64)
print(weights.shape)  # (5, 5)

# --- Camada com projeções W_q, W_k, W_v ---
layer = SelfAttention(d_model=128, d_k=64, d_v=64)
X = np.random.randn(10, 128)  # sequência de 10 tokens
output, weights = layer.forward(X)
print(output.shape)   # (10, 64)
```

---

## Explicação da Normalização por √d_k

A fórmula central é:

```
Attention(Q, K, V) = softmax( Q · Kᵀ / √d_k ) · V
```

### Por que dividir por √d_k?

O produto escalar `Q · Kᵀ` cresce em magnitude conforme `d_k` aumenta. Intuitivamente, se `Q` e `K` têm componentes com média 0 e variância 1, o produto interno de dois vetores de dimensão `d_k` tem **variância `d_k`** (soma de `d_k` termos de variância 1).

Dividir pela **raiz quadrada** de `d_k` traz a variância dos scores de volta para ~1, independentemente da dimensão. Isso evita que o softmax entre em regiões de **gradiente muito pequeno** (quando os scores ficam muito grandes, o softmax "satura" — uma dimensão recebe quase todo o peso e o gradiente desaparece).

No código (`attention/scaled_dot_product.py`):

```python
d_k = Q.shape[-1]
scores = Q @ K.swapaxes(-2, -1)   # QKᵀ
scores = scores / np.sqrt(d_k)    # normalização
```

---

## Exemplo Numérico

**Input (seq_len=2, d_k=2):**

```
Q = K = [[1, 0],    V = [[1, 0],
          [0, 1]]         [0, 1]]
```

**Cálculo passo a passo:**

```
scores = Q · Kᵀ = [[1, 0],
                   [0, 1]]

scores / √2 = [[0.7071,  0    ],
               [0,       0.7071]]

softmax(linha 0) → [0.6746, 0.3254]
softmax(linha 1) → [0.3254, 0.6746]

output = attention_weights · V
output[0] = 0.6746 · [1,0] + 0.3254 · [0,1] = [0.6746, 0.3254]
output[1] = 0.3254 · [1,0] + 0.6746 · [0,1] = [0.3254, 0.6746]
```

**Output esperado:**

```
output = [[0.6746, 0.3254],
          [0.3254, 0.6746]]

attention_weights = [[0.6746, 0.3254],
                     [0.3254, 0.6746]]
```

---

## Referências

- Vaswani, A. et al. (2017). *Attention Is All You Need*. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
