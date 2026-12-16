"""Sphinx configuration for the ls-bayesian documentation."""

import re
import shutil
from importlib import metadata
from pathlib import Path

from sphinx.application import Sphinx

# -- Project information ---------------------------------------------------------------------------
project = "ls-bayesian"
author = "Maximilian Kruse"
copyright = "2026, Maximilian Kruse"  # noqa: A001
try:
    release = metadata.version("ls-bayesian")
except metadata.PackageNotFoundError:
    release = "unknown"

# -- General configuration -------------------------------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
    "sphinx_design",
    "myst_nb",
]
exclude_patterns = ["_build", "_templates", "**.ipynb_checkpoints"]
templates_path = ["_templates"]
default_role = "code"

# -- Markdown pages and notebooks ------------------------------------------------------------------
myst_enable_extensions = ["amsmath", "colon_fence", "dollarmath"]
myst_heading_anchors = 3
# The notebooks in the repository carry no outputs (nbstripout), so they are executed on build. They
# are also executed by the test suite, which checks their results.
nb_execution_mode = "cache"
nb_execution_timeout = 600
nb_execution_raise_on_error = True

# -- API documentation -----------------------------------------------------------------------------
autosummary_generate = True
autosummary_imported_members = False
# Types are documented in the docstrings. The annotations carry beartype constraints, which are not
# meant to be rendered.
autodoc_typehints = "none"
autodoc_member_order = "bysource"
autodoc_default_options = {"members": True, "show-inheritance": True}
autodoc_class_signature = "separated"

napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_ivar = True
# Overview sections of module docstrings, listing names with a description
napoleon_custom_sections = [
    ("Classes", "params_style"),
    ("Functions", "params_style"),
    ("Types", "params_style"),
    ("Type aliases", "params_style"),
]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
}
intersphinx_timeout = 10

# -- HTML output -----------------------------------------------------------------------------------
html_theme = "pydata_sphinx_theme"
html_title = "ls-bayesian"
html_static_path = ["_static"]
html_favicon = "images/favicon.svg"
html_css_files = ["custom.css"]
html_theme_options = {
    "logo": {
        "text": "ls-bayesian",
        "image_light": "images/logo-light.svg",
        "image_dark": "images/logo-dark.svg",
    },
    "github_url": "https://github.com/maximilian-kruse/ls-bayesian",
    "navigation_with_keys": False,
    "show_toc_level": 2,
    "footer_start": ["copyright"],
    "footer_end": ["theme-version"],
}


# -- Tutorial notebooks ----------------------------------------------------------------------------
def _copy_notebooks(app: Sphinx) -> None:
    """Copy the example notebooks, with their data files, into the source tree.

    The notebooks live in `examples/`. MyST resolves relative links against the real path of a
    document, which breaks for symlinks that point out of the source tree. Copies keep the
    relative links between the notebooks valid in the documentation and in Jupyter alike, and the
    notebooks find their data files when they are executed.
    """
    source = Path(app.confdir).parent / "examples"
    target = Path(app.confdir) / "tutorials"
    shutil.copytree(
        source, target, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".ipynb_checkpoints")
    )


_INLINE_MATH = re.compile(r"(?<![\\$])\$(?!\$)(.+?)(?<![\\$])\$", re.DOTALL)


def _convert_dollar_math(
    app: Sphinx,  # noqa: ARG001
    what: str,  # noqa: ARG001
    name: str,  # noqa: ARG001
    obj: object,  # noqa: ARG001
    options: object,  # noqa: ARG001
    lines: list[str],
) -> None:
    """Convert the `$...$` and `$$...$$` math of the docstrings into reStructuredText.

    Inline math becomes the `math` role and a display block, delimited by lines with `$$`, a `math`
    directive. This has to happen on the raw text: reStructuredText would read a subscript like
    `u_\\nu` as a hyperlink reference before any later transform could see the math.
    """
    converted: list[str] = []
    in_block = False
    for line in lines:
        if line.strip() == "$$":
            indent = line[: len(line) - len(line.lstrip())]
            if in_block:
                converted.append("")
            else:
                converted.extend([f"{indent}.. math::", ""])
            in_block = not in_block
        elif in_block:
            converted.append("   " + line)
        else:
            converted.append(line)
    text = _INLINE_MATH.sub(lambda match: f":math:`{match.group(1)}`", "\n".join(converted))
    lines[:] = text.split("\n")


def _drop_methods_section(
    app: Sphinx,  # noqa: ARG001
    what: str,  # noqa: ARG001
    name: str,  # noqa: ARG001
    obj: object,  # noqa: ARG001
    options: object,  # noqa: ARG001
    lines: list[str],
) -> None:
    """Remove the `Methods:` overview from class docstrings.

    Napoleon turns it into method directives, which duplicate the ones autodoc generates for the
    members of the class.
    """
    start = next((index for index, line in enumerate(lines) if line.strip() == "Methods:"), None)
    if start is None:
        return
    end = start + 1
    while end < len(lines) and (not lines[end].strip() or lines[end].startswith((" ", "\t"))):
        end += 1
    del lines[start:end]


def setup(app: Sphinx) -> None:
    """Register the notebook copy step and the docstring preprocessing."""
    app.connect("builder-inited", _copy_notebooks)
    app.connect("autodoc-process-docstring", _convert_dollar_math, priority=90)
    app.connect("autodoc-process-docstring", _drop_methods_section, priority=100)
