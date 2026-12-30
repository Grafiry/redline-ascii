# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from redline import MODES, Renderer, text, tiles_for
from redline.raster import refine


class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.image = cv.imread(
            str(Path(__file__).resolve().parents[1] / "examples/bridge.png")
        )[:, :, ::-1]
        cls.r = Renderer(47)

    def test_bundled_weights(self):
        self.assertEqual(sum(p.numel() for p in self.r.net.parameters()), 15532239)
        self.assertFalse(self.r.net.training)

    def test_independent_frames(self):
        a = self.r.cells(self.image)
        self.assertEqual(a.shape, (13, 47, 4))
        black = self.r.cells(np.zeros_like(self.image))
        self.assertTrue(np.all(black == [32, 0, 0, 0]))
        self.assertTrue(np.array_equal(a, self.r.cells(self.image)))

    def test_modes(self):
        for m in MODES:
            with self.subTest(mode=m):
                r = self.r if m == "neural" else Renderer(47, m)
                cells = r.cells(self.image)
                self.assertTrue(np.all((cells[..., 0] >= 32) & (cells[..., 0] < 127)))
                self.assertEqual([len(s) for s in text(cells).splitlines()], [47] * 13)
                self.assertTrue(text(cells, True).endswith("\x1b[0m\n"))
                self.assertEqual(r.raster(self.image).shape, (312, 564, 3))
                self.assertEqual(r.raster(self.image, False, False).dtype, np.uint8)

    def test_detail(self):
        x = self.r.raster(self.image)
        self.assertGreater(np.mean(x != self.r.raster(self.image, detail=False)), 0.001)
        t = tiles_for(self.image, 47)
        cells = self.r.cells(self.image)
        fine, w = refine(t, cells, self.r.head)
        self.assertTrue(np.all((w >= 0) & (w <= 1)))
        self.assertEqual(fine.shape, (26, 94, 4))

    def test_inputs(self):
        with self.assertRaises(ValueError):
            text(np.array([[[27, 0, 0, 0]]]))
        with self.assertRaises(ValueError):
            Renderer(32, "missing")
        with self.assertRaises(ValueError):
            self.r.cells(self.image[:, :, 0])
        with self.assertRaises(ValueError):
            tiles_for(self.image, 0)


if __name__ == "__main__":
    unittest.main()
