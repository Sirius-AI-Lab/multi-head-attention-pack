# Multi-Head Attention — One Sentence, Many Readings

A hands-on companion to the Sirius AI Lab visual tutorial.

## Get started

Use Python 3.9+ and NumPy:

```bash
python -m pip install -r requirements.txt
python starter_code.py
python solution.py
```

The starter contains three exercises and built-in checks. The full solution computes the exact five-token example used in the video, including the single-head baseline, two separate attention patterns, concatenation, and causal masking.

## Expected results for **sat**

| Pattern | The | cat | sat | on | mat |
|---|---:|---:|---:|---:|---:|
| One head | 0.09 | 0.40 | 0.09 | 0.02 | 0.40 |
| Head 1 | 0.08 | 0.68 | 0.08 | 0.08 | 0.08 |
| Head 2 | 0.09 | 0.09 | 0.09 | 0.01 | 0.73 |

Concatenated output: `[1.68, 1.51, 1.72, 0.36]`.

Calculations retain full precision; displayed numbers are rounded. The illustrated head roles are deliberately designed, not learned or guaranteed. Real heads learn projections from the full embedding and use an output projection after concatenation. A single head can retain multiple features; its limitation in this comparison is one attention distribution per query.

Start with the exercises, compare your values with the cheatsheet, and then try different input vectors.
