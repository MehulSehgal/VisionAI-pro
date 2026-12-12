import unittest
import numpy as np
import torch

import app


class DummyAgent(app.BaseAgent):
    def __init__(self, findings):
        super().__init__("Dummy Agent")
        self._findings = findings

    def act(self, image):
        self._log(app.Phase.ACT, "Running dummy tool", "ok")
        return self._findings


class FailingAgent(app.BaseAgent):
    def __init__(self):
        super().__init__("Failing Agent")

    def act(self, image):
        raise RuntimeError("simulated failure")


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

    def test_face_cascade_loads(self):
        cascade = app.ModelManager.get_face_cascade()
        try:
            self.assertFalse(cascade.empty())
        finally:
            app.ModelManager._cache.pop("face", None)

    def test_base_agent_lifecycle(self):
        agent = DummyAgent({"objects": ["cat"]})
        out = agent.run(np.zeros((8, 8, 3), dtype=np.uint8))
        self.assertEqual(out.confidence, 0.85)
        self.assertGreaterEqual(out.duration_ms, 0.0)
        self.assertEqual(len(out.chain), 4)

    def test_vision_cnn_forward_and_backward(self):
        model = app.VisionCNN(num_classes=10)
        x = torch.randn(2, 3, 64, 64)
        out = model(x)
        self.assertEqual(tuple(out.shape), (2, 10))
        loss = out.sum()
        loss.backward()
        has_grads = any(p.grad is not None for p in model.parameters())
        self.assertTrue(has_grads)

    def test_nn_demo_report(self):
        img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        rpt = app.nn_demo(img)
        self.assertIn("Neural Network Demo", rpt)
        self.assertIn("Training Simulation", rpt)

    def test_orchestrator_handles_failing_agent(self):
        orch = app.Orchestrator()
        orch.agents = [DummyAgent({"objects": [{"class": "car", "conf": 0.9}]}), FailingAgent()]
        rpt = orch.run(np.zeros((16, 16, 3), dtype=np.uint8))
        self.assertIn("Dummy Agent", rpt)
        self.assertIn("Failing Agent", rpt)
        self.assertIn("Final Summary", rpt)

    def test_process_video_empty_path(self):
        msg, out = app.process_video("")
        self.assertIsNone(out)
        self.assertIn("Please upload a video", msg)

    def test_running_in_streamlit_false_by_default(self):
        self.assertFalse(app._running_in_streamlit())


if __name__ == "__main__":
    unittest.main()
