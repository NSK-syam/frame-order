"""Run: python3 test_order.py  (needs numpy + Pillow)"""
import os
import random
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))


def run(dirpath):
    out = subprocess.run([sys.executable, os.path.join(HERE, 'order.py'), dirpath],
                         capture_output=True, text=True, check=True).stdout
    return out.split()


def neighbours_right(pred, truth):
    pos = {f: i for i, f in enumerate(truth)}
    p = [pos[f] for f in pred]
    return sum(abs(a - b) == 1 for a, b in zip(p, p[1:])) / (len(p) - 1)


# The example from the README: digits 1..5.
digits = run(os.path.join(HERE, 'examples', 'digits'))
assert digits == ['27cecfd2.png', '4e8585ae.png', '79e53b10.png', 'c93f39e4.png', '914dc7bc.png'], digits

# A scrolling texture, one pixel per frame, saved under random names.
rng = np.random.default_rng(0)
world = (rng.random((140, 400, 3)) * 255).astype(np.uint8)
with tempfile.TemporaryDirectory() as tmp:
    truth = []
    for t in range(60):
        name = '%08x.png' % random.Random(t).getrandbits(32)
        Image.fromarray(world[:, t:t + 160]).save(os.path.join(tmp, name))
        truth.append(name)
    pred = run(tmp)
    assert sorted(pred) == sorted(truth)
    assert neighbours_right(pred, truth) == 1.0, neighbours_right(pred, truth)

print('ok')
