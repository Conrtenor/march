import hashlib
import os
import unittest
from importlib import resources

import numpy as np

from march.chocolate import WIDTH, Chocolate, load

RELEASE_SHA256 = '1f2a7ed23c0f1ae70e7ce72c2f308f54567993d13834f34cb06e37f6c75f5c54'


def text_windows(n=64, seed=0):
    rng = np.random.default_rng(seed)
    src = (b'def add(a, b):\n    return a + b\n\n' * 40 + bytes(rng.integers(32, 127, 4000).astype(np.uint8)))
    arr = np.frombuffer(src, np.uint8)
    return np.stack([arr[i:i + WIDTH] for i in range(n)])


class Checkpoint(unittest.TestCase):
    def test_packaged_checkpoint_is_the_release(self):
        raw = resources.files('march.chocolate').joinpath('model/chocolate.bin').read_bytes()
        self.assertEqual(len(raw), 99223)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), RELEASE_SHA256)

    def test_pack_round_trip(self):
        raw = resources.files('march.chocolate').joinpath('model/chocolate.bin').read_bytes()
        self.assertEqual(Chocolate.unpack(raw).pack(), raw)


class Prediction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load()

    def test_distributions_sum_to_one(self):
        p = self.model.predict_proba(text_windows())
        self.assertEqual(p.shape, (64, 256))
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-4)
        self.assertTrue((p >= 0).all())

    def test_predict_next_is_the_most_likely_byte(self):
        w = text_windows()
        np.testing.assert_array_equal(self.model.predict_next(w), self.model.predict_proba(w).argmax(1))

    def test_learns_a_repeat_in_the_window(self):
        w = np.frombuffer((b'def add(a, b):\n    return a + b\n\n' * 10)[-WIDTH - 1:-1], np.uint8)[None]
        self.assertEqual(bytes(self.model.predict_next(w)), b'\n')

    def test_deterministic(self):
        w = text_windows()
        np.testing.assert_array_equal(self.model.predict_proba(w), self.model.predict_proba(w))


@unittest.skipUnless(os.environ.get('MARCH_FULL_FIT'), 'set MARCH_FULL_FIT=1 to train from scratch (about 10 s, CPython 3.12.16)')
class Training(unittest.TestCase):
    def test_fit_reproduces_the_release(self):
        from benchmarks.stdlib_split import split
        from march.chocolate.training.fit import fit
        _, report = fit(split())
        self.assertEqual(report['sha256'], RELEASE_SHA256)


if __name__ == '__main__':
    unittest.main()
