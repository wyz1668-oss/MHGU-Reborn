"""Synthetic tests for the Kirin builder, without the codec or any game data."""

import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import kirin_silver as kirin


class KirinTests(unittest.TestCase):
    def test_existing_output_is_protected(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            with self.assertRaises(FileExistsError):
                kirin.build(folder, folder, folder, folder)

    def test_wrong_revision_stops_before_codec(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            src = folder / "test.arc"
            src.write_bytes(b"unknown")
            with self.assertRaisesRegex(ValueError, "Unsupported input"):
                kirin.build(src, src, folder, folder / "out")
            self.assertFalse((folder / "out").exists())

    def test_mismatched_texture_stops_before_codec(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            src = folder / "test"
            src.write_bytes(b"synthetic")
            digest = kirin.sha(src.read_bytes())
            (folder / "em011_00_BM.tex").write_bytes(b"unexpected")
            with (
                patch.multiple(kirin, GU_SHA=digest, WORLD_SHA=digest),
                self.assertRaisesRegex(ValueError, "em011_00_BM"),
            ):
                kirin.build(src, src, folder, folder / "out")
            self.assertFalse((folder / "out").exists())

    def test_d4_mesh_flags_and_offsets(self):
        data = bytearray(8192)
        struct.pack_into("<4s4HII", data, 0, b"MOD\0", 212, 25, 15, 1, 3, 4)
        struct.pack_into(
            "<10I", data, 24, 60, 0, 1, 144, 4400, 4432, 4608, 6000, 6060, 6068
        )
        struct.pack_into(
            "<HH7I", data, 4608, 1, 3, 2 | (4 << 12), 9 | (20 << 16), 0, 0, 0, 0, 3
        )
        model = kirin.parse(data)
        mesh = model["mesh_list"][0]
        self.assertEqual((mesh["group"], mesh["material"]), (2, 4))
        self.assertEqual((mesh["stride"], mesh["weights"]), (20, 1))
        self.assertEqual((len(model["vb"]), len(model["ib"])), (60, 8))


if __name__ == "__main__":
    unittest.main()
