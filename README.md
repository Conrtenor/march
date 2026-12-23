# mArch Chocolate

Chocolate (mArch version 1) predicts the next byte of a text from the 256 bytes before
it. There's no neural network inside: it counts. It trains on 10 million bytes in about
9 seconds on a laptop CPU, stores its whole model in 99,223 bytes, and returns a full
next-byte distribution for 128 positions in about 33 µs.

## How it works

1. **Counted tables** on a few byte positions before the target, chosen by search.
2. **Relationship rules** between bytes, found by search over counts.
3. **Copying** from the context window, with a learned estimate of when a copy can be
   trusted.
4. **A protected fallback** that improves predictions without disturbing correct copies.
5. **Learned overrides** for when to replace a first-ranked copy, and arithmetic series
   rules (hex escapes, counters).
6. **Runtime adaptation** to ordered records and to line prefixes seen earlier in the
   window.

Every stage is fitted from counts on the training bytes. There's no gradient-trained
network anywhere in it.

## Results

Measured on held-out Python source (CPython 3.12.16 standard library files not used in
training), 359,552 targets. The Transformer is a byte-level INT8 model of the same
storage, trained on the same data.

| | Chocolate | INT8 Transformer |
|---|---:|---:|
| Stored model | 99,223 B | 100,212 B |
| Top-1 accuracy | **74.07%** | 67.95% |
| Top-5 accuracy | **89.65%** | 86.98% |
| Bits per byte | **1.545** | 1.740 |
| Training time, 10M bytes, CPU | **8.7 s** | 77.0 s |
| Peak memory while training | **678 MB** | 740 MB |
| CPU time per 128 predictions | **33 µs** | 880 µs |

On text that isn't Python, from the same Python-trained checkpoint:

| Held-out text | Chocolate top-1 | INT8 Transformer top-1 |
|---|---:|---:|
| Manual pages | 54.49% | 37.39% |
| C SDK headers | 62.36% | 39.68% |
| Dictionary words | 70.51% | 30.50% |
| English prose (CUPS documentation) | 59.12% | 48.93% |

The numbers are in [`results/`](results/). The Python benchmark is reproducible with the
scripts below. The other four corpora were built from documentation installed on the
measuring machine (Apple Silicon, macOS) and aren't redistributed.

## Use

The native kernel uses ARM NEON, so it needs an ARM64 CPU (for example Apple Silicon)
and a C compiler. Tested with Python 3.12 and NumPy.

```sh
make                      # builds src/march/chocolate/_kernels/recall_kernel.so
pip install -e .
```

```python
import numpy as np
from march.chocolate import load

model = load()                                         # the packaged Python checkpoint
context = np.frombuffer(b"def add(a, b):\n    return".rjust(256, b" "), np.uint8)
proba = model.predict_proba(context[None])             # [1, 256], sums to 1
print(bytes(model.predict_next(context[None])))       # the most likely next byte
```

Inputs are `[n, 256]` arrays of `uint8`: each row is the 256 bytes before the byte to
predict.

## Reproduce

The benchmark rebuilds its data from the local Python standard library. Nothing is
downloaded, and every split is checked against the SHA-256 recorded at measurement time,
so it needs CPython 3.12.16 exactly.

```sh
PYTHONPATH=src:. python -m benchmarks.chocolate_bench          # test score and latency
PYTHONPATH=src:. python -m benchmarks.chocolate_bench --fit    # also train from scratch
MARCH_FULL_FIT=1 make test
```

`--fit` trains all five stages from scratch and checks that the result is the shipped
checkpoint byte for byte. Training on your own data uses the same call,
`march.chocolate.training.fit.fit((train_bytes, {"validation": blocks, "test": blocks}, manifest))`.
The stages currently check that the split matches the recorded Python benchmark, so other
data needs those checks removed. The settings the original searches chose are in
`src/march/chocolate/training/settings/`.

## Layout

| Path | What it is |
|---|---|
| `src/march/chocolate/` | The model: tables, recall, discovery rules, override, checkpoint format |
| `src/march/chocolate/native/` | The C kernel for prediction and training |
| `src/march/chocolate/training/` | The five training stages and their chosen settings |
| `src/march/chocolate/model/chocolate.bin` | The 99,223-byte Python-trained checkpoint |
| `benchmarks/` | The Python benchmark split and the measurement script |
| `results/` | Recorded measurements |
| `tests/` | Tests |

## License

MIT. See [LICENSE](LICENSE).

## Contributors

- Mert, author
- Claude (Anthropic), contributed code, measurements and documentation
