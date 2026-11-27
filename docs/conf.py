# Sphinx configuration for the TESSERA documentation (built on Read the Docs, see ../.readthedocs.yaml).
import os
import sys

sys.path.insert(0, os.path.abspath(".."))

# scipy.stats inspects sys.modules["torch"] when it is first imported; import it before torch is mocked below.
import scipy.sparse  # noqa: E402,F401
import scipy.stats  # noqa: E402,F401

project = "TESSERA"
author = "The TESSERA authors"
copyright = "2026, The TESSERA authors"
release = "0.1.0"
version = "0.1"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
master_doc = "index"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# The API pages import tessera; heavy or compiled dependencies are mocked so that Read the Docs does not install them.
autodoc_mock_imports = [
    "torch", "cooler", "cooltools", "scanpy", "anndata", "umap", "numba", "h5py",
    "leidenalg", "igraph", "joblib", "seaborn", "sklearn", "tqdm", "sparse",
]
autosummary_generate = True
autodoc_default_options = {"members": True, "undoc-members": False, "show-inheritance": False}
autodoc_typehints = "description"
napoleon_numpy_docstring = True
napoleon_google_docstring = True

myst_enable_extensions = ["colon_fence", "deflist"]
myst_heading_anchors = 3

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
}

html_theme = "furo"
html_title = "TESSERA"
html_static_path = ["_static"]
