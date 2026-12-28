# 1.2 self-attention math with tiny numbers (NumPy)
# TODO: implement
# 1.2 self-attention math with tiny numbers (NumPy)
import numpy as np


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))  # subtract max: avoids overflow
    return e / e.sum(axis=-1, keepdims=True)


def self_attention(X, Wq, Wk, Wv):
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    scores = Q @ K.T / np.sqrt(K.shape[-1])
    weights = softmax(scores)
    return scores, weights, weights @ V


def main():
    np.set_printoptions(precision=2, suppress=True)
    # 3 tokens, each a 2-number embedding
    X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    # identity weights so you can follow by hand; a real model learns these
    I = np.eye(2)
    scores, weights, out = self_attention(X, I, I, I)
    print("scores (who matches whom):\n", scores)
    print("weights (each row sums to 1):\n", weights)
    print("output (weighted mix of V):\n", out)


if __name__ == "__main__":
    main()