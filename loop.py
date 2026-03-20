import numpy as np
import re
from collections import Counter

np.random.seed(42)

CORPUS = """
The king and the queen ruled the kingdom with wisdom and grace.
The prince and the princess lived in the royal palace.
The knight served the king and protected the kingdom.
The dragon lived in the mountains far from the kingdom.
The wizard cast spells and advised the queen.
The king rode a horse through the forest near the kingdom.
The queen wore a golden crown and a beautiful gown.
The knight fought the dragon to protect the princess.
The wizard and the knight were friends in the royal court.
The prince wanted to become a brave knight someday.
"""

def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())

def build_vocab(tokens: list[str], min_count: int = 1):
    counts = Counter(tokens)
    vocab = [w for w, c in counts.items() if c >= min_count]
    w2i = {w: i for i, w in enumerate(vocab)}
    i2w = {i: w for w, i in w2i.items()}
    freqs = np.array([counts[w] for w in vocab], dtype=np.float32)
    return w2i, i2w, freqs

def build_skipgram_pairs(tokens: list[str], w2i: dict, window: int = 2):
    indices = [w2i[t] for t in tokens if t in w2i]
    pairs = []
    for i, center in enumerate(indices):
        lo = max(0, i - window)
        hi = min(len(indices), i + window + 1)
        for j in range(lo, hi):
            if j != i:
                pairs.append((center, indices[j]))
    return pairs

def build_neg_table(freqs: np.ndarray, table_size: int = 1_000_000) -> np.ndarray:
    powered = freqs ** 0.75
    probs = powered / powered.sum()
    return np.random.choice(len(freqs), size=table_size, p=probs)

def init_embeddings(vocab_size: int, embed_dim: int):
    scale = 0.5 / embed_dim
    W = np.random.uniform(-scale, scale, (vocab_size, embed_dim)).astype(np.float32)
    C = np.zeros((vocab_size, embed_dim), dtype=np.float32)
    return W, C

def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -10, 10)))

def sgns_step(center_idx: int,
              context_idx: int,
              neg_indices: np.ndarray,
              W: np.ndarray,
              C: np.ndarray,
              lr: float) -> float:

    v_c = W[center_idx]
    u_o = C[context_idx]
    u_n = C[neg_indices]

    dot_pos = np.dot(v_c, u_o)
    dot_neg = u_n @ v_c

    sig_pos = sigmoid(dot_pos)
    sig_neg = sigmoid(dot_neg)

    eps = 1e-7
    loss = -np.log(sig_pos + eps) - np.sum(np.log(1 - sig_neg + eps))

    grad_u_o = (sig_pos - 1.0) * v_c

    grad_u_n = sig_neg[:, None] * v_c[None, :]

    grad_v_c = (sig_pos - 1.0) * u_o + sig_neg @ u_n

    W[center_idx] -= lr * grad_v_c
    C[context_idx] -= lr * grad_u_o
    C[neg_indices] -= lr * grad_u_n

    return float(loss)

def train(embed_dim: int = 30,
          window: int = 2,
          num_negatives: int = 5,
          epochs: int = 200,
          lr: float = 0.025,
          lr_min: float = 0.0001):

    tokens  = tokenize(CORPUS)
    w2i, i2w, freqs = build_vocab(tokens)
    pairs = build_skipgram_pairs(tokens, w2i, window)
    neg_tbl = build_neg_table(freqs)

    V = len(w2i)
    W, C = init_embeddings(V, embed_dim)

    total_steps = len(pairs) * epochs
    step = 0

    print(f"Vocab size : {V}")
    print(f"Pairs/epoch: {len(pairs)}")
    print(f"Embed dim  : {embed_dim}")
    print(f"Negatives  : {num_negatives}")
    print(f"Epochs     : {epochs}\n")

    for epoch in range(epochs):
        epoch_loss = 0.0

        lr_t = max(lr_min, lr * (1 - step / total_steps))

        np.random.shuffle(pairs)

        for center_idx, context_idx in pairs:
            neg_idx = neg_tbl[np.random.randint(0, len(neg_tbl), num_negatives)]
            neg_idx[neg_idx == context_idx] = (context_idx + 1) % V

            loss = sgns_step(center_idx, context_idx, neg_idx, W, C, lr_t)
            epoch_loss += loss
            step += 1

        if (epoch + 1) % 20 == 0:
            avg = epoch_loss / len(pairs)
            print(f"Epoch {epoch+1:4d} | lr={lr_t:.5f} | avg loss={avg:.4f}")

    return W, C, w2i, i2w

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def most_similar(word: str, W: np.ndarray, w2i: dict, i2w: dict, top_n: int = 5):
    if word not in w2i:
        return []
    idx = w2i[word]
    vec = W[idx]
    sims = W @ vec / (np.linalg.norm(W, axis=1) * np.linalg.norm(vec) + 1e-8)
    sims[idx] = -1
    top = np.argsort(sims)[::-1][:top_n]
    return [(i2w[i], float(sims[i])) for i in top]

if __name__ == "__main__":
    W, C, w2i, i2w = train()

    print("\nNearest neighbours")
    for query in ["king", "knight", "dragon", "queen", "wizard"]:
        neighbours = most_similar(query, W, w2i, i2w, top_n=4)
        nb_str = ", ".join(f"{w}({s:.2f})" for w, s in neighbours)
        print(f"  {query:10s} → {nb_str}")