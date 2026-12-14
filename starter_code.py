"""Sirius AI Lab | Multi-head attention from scratch: 3 exercises.

Install: python -m pip install numpy
Run:     python starter_code.py
Fill in the three TODOs, then rerun to check your work.
"""
import numpy as np

WORDS = ("The", "cat", "sat", "on", "mat")
X = np.array([[1, 0, 1, 0], [2, 2, 1, 2], [1, 2, 1, 2],
              [1, 0, 0, 1], [1, 0, 2, 0]], dtype=float)
SAT = WORDS.index("sat")
PAIRS1, PAIRS2 = np.split(X, 2, axis=-1)
assert X.shape == (5, 4)
assert PAIRS1.shape == PAIRS2.shape == (5, 2)

WQ1 = np.array([[0, 1], [0, 1]], dtype=float)
WK1 = np.array([[0, 1], [-1, 0]], dtype=float)
WQ2 = np.array([[-1, 0], [-1, 0]], dtype=float)
WK2 = np.array([[-1, 0], [0, 0]], dtype=float)

q1, k1 = PAIRS1 @ WQ1, PAIRS1 @ WK1
q2, k2 = PAIRS2 @ WQ2, PAIRS2 @ WK2
assert q1.shape == k1.shape == q2.shape == k2.shape == (5, 2)


def softmax(scores):
    # TODO: 1. Stable row-wise softmax. Subtract the row maximum,
    # exponentiate, then divide each row by its own exponential sum.
    # Hint: axis=-1, keepdims=True. -inf entries must become zero.
    raise NotImplementedError("Exercise 1: softmax")


def attention(q, k, v, causal=False):
    # TODO: 2. Scores = q @ k.T; divide by sqrt(key dimension).
    # For causal=True set strictly upper-triangular scaled scores to -inf
    # BEFORE softmax. Then multiply the weight matrix by v.
    # Return (weights, output). Do not round intermediate values.
    raise NotImplementedError("Exercise 2: scaled dot-product attention")


def concatenate_heads(*outputs):
    # TODO: 3. Concatenate along the last (feature) axis; retain all tokens.
    # For two (5,2) arrays, the result must have shape (5,4).
    raise NotImplementedError("Exercise 3: concatenate heads")


def check_exercises():
    s = softmax(np.array([[2.12, 4.24, 2.12]]))
    assert s.shape == (1, 3)
    np.testing.assert_allclose(s.sum(axis=-1), [1])
    w1, o1 = attention(q1, k1, PAIRS1)
    w2, o2 = attention(q2, k2, PAIRS2)
    assert w1.shape == w2.shape == (5, 5)
    np.testing.assert_allclose(w1.sum(axis=-1), np.ones(5))
    np.testing.assert_allclose(w2.sum(axis=-1), np.ones(5))
    np.testing.assert_allclose(np.round(w1[SAT], 2), [.08,.68,.08,.08,.08])
    np.testing.assert_allclose(np.round(w2[SAT], 2), [.09,.09,.09,.01,.73])
    joined = concatenate_heads(o1, o2)
    assert joined.shape == X.shape
    np.testing.assert_allclose(np.round(joined[SAT], 2), [1.68,1.51,1.72,.36])
    m1, _ = attention(q1, k1, PAIRS1, causal=True)
    m2, _ = attention(q2, k2, PAIRS2, causal=True)
    np.testing.assert_allclose(m1.sum(axis=-1), np.ones(5))
    np.testing.assert_allclose(m2.sum(axis=-1), np.ones(5))
    np.testing.assert_array_equal(np.triu(m1, 1), np.zeros((5, 5)))
    np.testing.assert_array_equal(np.triu(m2, 1), np.zeros((5, 5)))
    np.testing.assert_allclose(np.round(m1[SAT, :3], 2), [.10,.81,.10])
    np.testing.assert_allclose(np.round(m2[SAT, :3], 2), [.33,.33,.33])
    print("Head 1 weights:", np.round(w1[SAT], 2))
    print("Head 2 weights:", np.round(w2[SAT], 2))
    print("Joined sat:", np.round(joined[SAT], 2))
    print("All exercises passed!")


if __name__ == "__main__":
    print("Input:", dict(zip(WORDS, X.astype(int).tolist())))
    print("Complete the three exercises to reproduce the video's results.")
    try:
        check_exercises()
    except NotImplementedError as exc:
        print(f"Next: {exc}")
