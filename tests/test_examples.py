"""Run the example notebooks' code so they keep working with the library."""
import json
import os
import matplotlib.pyplot as plt
import pytest

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")
NOTEBOOKS = [os.path.join(d, f) for d, _, fs in os.walk(EXAMPLES) for f in fs
             if f.endswith(".ipynb") and ".ipynb_checkpoints" not in d]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=os.path.basename)
def test_notebook_runs(path, monkeypatch, tmp_path):
    monkeypatch.chdir(os.path.dirname(path))
    cells = json.load(open(path))["cells"]
    namespace = {"__name__": "__main__"}
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        exec(compile(source, path, "exec"), namespace)
        anim = namespace.pop("anim", None)
        if anim is not None:
            # Draw every frame, as displaying or saving the animation would
            for frame in anim.new_frame_seq():
                anim._draw_frame(frame)
            anim._draw_was_started = True  # silence the "never rendered" warning
    plt.close("all")
