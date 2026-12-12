import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from streamlit_app import TOOLS


APP_PATH = Path(__file__).parents[1] / "streamlit_app.py"


class TestStreamlitApp(unittest.TestCase):
    def test_all_tools_render_without_errors(self):
        app = AppTest.from_file(str(APP_PATH)).run(timeout=30)

        self.assertEqual(app.pills[0].value, "Object Detection")
        self.assertTrue(next(button for button in app.button if button.label == "Run detection").disabled)

        for tool in TOOLS:
            app.pills[0].set_value(tool).run(timeout=30)
            self.assertFalse(app.exception, f"{tool}: {[str(error.value) for error in app.exception]}")

    def test_tool_results_survive_navigation(self):
        app = AppTest.from_file(str(APP_PATH)).run(timeout=30)
        app.session_state["result-ml-pipeline"] = "Persisted classifier report."

        app.pills[0].set_value("ML Pipeline").run(timeout=30)
        app.pills[0].set_value("Segmentation").run(timeout=30)
        app.pills[0].set_value("ML Pipeline").run(timeout=30)

        self.assertEqual(
            app.session_state["result-ml-pipeline"],
            "Persisted classifier report.",
        )
        self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
