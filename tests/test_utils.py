import unittest
import numpy as np

import app


class DummyAgent(app.BaseAgent):
    def __init__(self, findings):
        super().__init__("Dummy Agent")
        self._findings = findings

    def act(self, image):
        self._log(app.Phase.ACT, "Running dummy tool", "ok")
        return self._findings


class TestUtils(unittest.TestCase):
    def test_to_rgb_from_grayscale(self):
        gray = np.zeros((16, 20), dtype=np.uint8)
        rgb = app._to_rgb(gray)
        self.assertEqual(rgb.shape, (16, 20, 3))
        self.assertEqual(rgb.dtype, np.uint8)

    def test_to_rgb_from_single_channel_3d(self):
        ch1 = np.full((8, 10, 1), 128, dtype=np.uint8)
        rgb = app._to_rgb(ch1)
        self.assertEqual(rgb.shape, (8, 10, 3))
        self.assertTrue(np.all(rgb == 128))

    def test_to_rgb_from_rgba_and_float(self):
        rgba = np.ones((6, 6, 4), dtype=np.float32) * 0.5
        rgb = app._to_rgb(rgba)
        self.assertEqual(rgb.shape, (6, 6, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertTrue(np.all((rgb >= 127) & (rgb <= 128)))

    def test_to_rgb_none_raises(self):
        with self.assertRaises(ValueError):
            app._to_rgb(None)

    def test_to_pil(self):
        arr = np.zeros((10, 12, 3), dtype=np.uint8)
        img = app._to_pil(arr)
        self.assertEqual(img.size, (12, 10))

    def test_format_concepts_table(self):
        md = app._format_concepts_table([("YOLO", "Detection"), ("CLIP", "Zero-shot")])
        self.assertIn("**YOLO**", md)
        self.assertIn("| **CLIP** | Zero-shot |", md)

    def test_model_manager_cache_helpers(self):
        app.ModelManager._cache.clear()
        self.assertEqual(app.ModelManager.loaded_models(), [])
        app.ModelManager._cache["dummy"] = object()
        self.assertEqual(app.ModelManager.loaded_models(), ["dummy"])
        cleared = app.ModelManager.clear_cache()
        self.assertEqual(cleared, 1)
        self.assertEqual(app.ModelManager.loaded_models(), [])

    def test_base_agent_lifecycle(self):
        agent = DummyAgent({"objects": ["cat"]})
        out = agent.run(np.zeros((8, 8, 3), dtype=np.uint8))
        self.assertEqual(out.confidence, 0.85)
        self.assertGreaterEqual(out.duration_ms, 0.0)
        self.assertEqual(len(out.chain), 4)


if __name__ == "__main__":
    unittest.main()
