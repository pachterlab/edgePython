# This code was written by Claude (Anthropic). The project was directed by Lior Pachter.
"""Global options for edgePython.

edgePython fixes some edgeR bugs by default. The ``edgeR`` option instead
reproduces edgeR's behaviour exactly, so that results can be matched with edgeR
when that is wanted:

>>> import edgepython as ep
>>> ep.set_options(edgeR=True)        # for the rest of the session
>>> with ep.option_context(edgeR=True):   # or only within a block
...     pass

It can also be set with the environment variable ``EDGEPYTHON_EDGER=1``, or
with the ``--edgeR`` flag of the MCP server.

Behaviours that differ between the default and edgeR mode:

- ``estimate_disp`` on a DGEList: by default the design is stored in the
  DGEList, as documented in edgeR. edgeR 5.0 (since 4.99.15) never stores it,
  so a later ``glm_ql_fit(y)`` without a design silently uses ``~group``.
- ``glm_ql_fit``: by default ``top_proportion`` sets the proportion of genes
  used for the working NB dispersion. edgeR 5.0 (since 4.99.0) has no such
  argument and silently ignores it; in edgeR mode it is ignored too.
- ``glm_lrt`` / ``glm_ql_ftest`` with a rank-1 contrast matrix of more than
  one column: by default the comparison is labelled with the first independent
  contrast column. edgeR pastes the whole matrix against the coefficient names
  (for example "1*grpB -1*grpC 2*NA -2*NA"); edgeR mode reproduces that label.

Cases where edgeR stops with an error (for example ``estimateDisp`` on zero
genes) are not reproduced: edgePython returns a result in both modes.
"""

import os
from contextlib import contextmanager

__all__ = ['set_options', 'get_option', 'option_context', 'edger_mode']


def _env_flag(name):
    return os.environ.get(name, '').strip().lower() in ('1', 'true', 'yes', 'on')


_OPTIONS = {'edgeR': _env_flag('EDGEPYTHON_EDGER')}


def _check(name):
    if name not in _OPTIONS:
        raise KeyError(f"Unknown edgePython option '{name}'. Options are: {', '.join(_OPTIONS)}")


def get_option(name):
    """Return the current value of an edgePython option."""
    _check(name)
    return _OPTIONS[name]


def set_options(**kwargs):
    """Set edgePython options, for example ``set_options(edgeR=True)``.

    Returns the previous values, so they can be restored with
    ``set_options(**old)``.
    """
    for name in kwargs:
        _check(name)
    old = {name: _OPTIONS[name] for name in kwargs}
    for name, value in kwargs.items():
        _OPTIONS[name] = bool(value)
    return old


@contextmanager
def option_context(**kwargs):
    """Temporarily set edgePython options within a ``with`` block."""
    old = set_options(**kwargs)
    try:
        yield
    finally:
        set_options(**old)


def edger_mode():
    """True when edgePython should reproduce edgeR exactly, bugs included."""
    return _OPTIONS['edgeR']
