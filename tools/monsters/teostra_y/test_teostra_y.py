"""Run with unittest discovery in this directory. No game files needed."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from build import validate
from model import parse
from wings import shape_wings


class TeostraTests(unittest.TestCase):
    def test_reject_wrong_input_before_build(self):
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / "input.arc"
            src.write_bytes(b"not em027")
            target = Path(folder) / "em027_00.arc"
            with self.assertRaisesRegex(ValueError, "Unsupported input"):
                validate(src, src, src, src, target)
            self.assertFalse(target.exists())

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / "em027_00.arc"
            src.write_bytes(b"original")
            with self.assertRaises(FileExistsError):
                validate(src, src, src, src, src)
            self.assertEqual(src.read_bytes(), b"original")

    def test_reject_other_model_versions(self):
        with self.assertRaises(ValueError):
            parse(b"MOD\0" + bytes(64))

    def test_symmetric_sweep_preserves_body_and_normalizes_weights(self):
        def mesh():
            p = np.array([[610.0, 45, 145], [-610.0, 45, 145], [0.0, 5, 300]])
            j = np.array([[24, 0, 0, 0], [28, 0, 0, 0], [7, 0, 0, 0]])
            n = np.tile([0.0, 1, 0], (3, 1))
            w = np.tile([1.0, 0, 0, 0], (3, 1))
            return p, n, None, j, w, None

        parts = {i: mesh() for i in (22, 23, 24)}
        slots = {i: mesh() for i in (15, 16, 21, 23, 24, 22, 25, 26)}
        shape_wings(parts, slots)
        for p, n, _, j, w, _ in slots.values():
            np.testing.assert_allclose(p[0], p[1] * [-1, 1, 1])
            np.testing.assert_allclose(p[2], [0, 5, 300])
            self.assertGreater(abs(p[0, 0] - 610), 1)
            np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1)
            np.testing.assert_allclose(w.sum(axis=1), 1)
            self.assertTrue((w >= 0).all())
            self.assertEqual(j[2, 0], 7)
