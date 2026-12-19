"""Sphinx configuration for the tessellography documentation."""
import os
import shutil
import tessellography

project = "tessellography"
author = "Kevin M. Dalton"
copyright = "2026, Kevin M. Dalton"
release = version = tessellography.__version__

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx.ext.githubpages",   # writes .nojekyll for GitHub Pages
]

# --- example notebooks ------------------------------------------------------
# The notebooks live in examples/ so they can be run on their own; copy them
# (with their data) into the source tree for each build.
HERE = os.path.dirname(__file__)
EXAMPLES = os.path.join(HERE, "..", "examples")
for src, dest in [("fft/2d_xtal.ipynb", "tutorials/2d_fft.ipynb"),
                  ("fft/serotonin.pdb", "tutorials/serotonin.pdb")]:
    os.makedirs(os.path.dirname(os.path.join(HERE, dest)), exist_ok=True)
    shutil.copyfile(os.path.join(EXAMPLES, src), os.path.join(HERE, dest))

nb_execution_mode = "force"      # always run notebooks, so the docs show current output
nb_execution_timeout = 600
nb_execution_raise_on_error = True
myst_enable_extensions = ["dollarmath", "colon_fence"]

# --- API reference ----------------------------------------------------------
autosummary_generate = True
autodoc_default_options = {"members": True, "member-order": "bysource"}
autodoc_typehints = "none"
napoleon_numpy_docstring = True
napoleon_google_docstring = False

# --- output -----------------------------------------------------------------
html_theme = "furo"
html_title = f"tessellography {version}"
html_theme_options = {
    "source_repository": "https://github.com/kmdalton/tessellography",
    "source_branch": "main",
    "source_directory": "docs/",
}
exclude_patterns = ["_build", "**.ipynb_checkpoints"]
templates_path = ["_templates"]
