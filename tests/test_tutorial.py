"""The code of the first tutorial runs, and its checks on itself hold."""

import contextlib
import io
import json
import unittest
from pathlib import Path

import matplotlib

NOTEBOOK = Path(__file__).resolve().parent.parent / "examples" / "GBGPU_tutorial.ipynb"


class TutorialTest(unittest.TestCase):
    def test_every_cell_runs(self):
        backend = matplotlib.get_backend()
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        names = {}
        try:
            for i, cell in enumerate(json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]):
                if cell["cell_type"] != "code":
                    continue
                code = compile("".join(cell["source"]), f"cell {i}", "exec")
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(code, names)
        finally:
            plt.close("all")
            matplotlib.use(backend)

        # the information matrix gives the same SNR as the inner product
        self.assertAlmostEqual(names["information"][0, 0] ** 0.5 / names["snr"], 1.0, places=5)
        # the third body moves the binary by one or two kilometres per second
        self.assertTrue(1e3 < names["A2"] < 2e3)


if __name__ == "__main__":
    unittest.main()
