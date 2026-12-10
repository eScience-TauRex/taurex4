

.. _installation:

============
Installation
============

TauREx 4 requires Python 3.10 or newer. A virtual environment is recommended
for every installation, whether you install a release or work from the source
tree. The ``smc`` sampler requires Python 3.11 or newer because its
``blackjax`` dependency does; ``laplace`` and ``nuts`` work on Python 3.10.

Installing from PyPI
~~~~~~~~~~~~~~~~~~~~

Install the released package with pip::

    pip install taurex

The differentiable backend is an optional extra. It installs JAX and
``blackjax``; the required ``numpyro`` and ``optax`` packages are already
installed with TauREx::

    pip install "taurex[differentiable]"

On Python 3.10 the extra installs JAX but skips ``blackjax``, so the
``laplace`` and ``nuts`` samplers are available and ``smc`` is not. Use Python
3.11 or newer for ``smc``.

To check the installation::

    python -c "import taurex; print(taurex.__version__)"

The ``taurex`` command should now be available::

    taurex --help

Once installation is complete, the fastest way to try TauREx is through the
:ref:`practical_examples`.

Installing from the git source (platform-independent)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

You can install the latest development version directly from the repository::

    pip install git+https://github.com/taurex-space/taurex4.git

You can also clone TauREx 4 and install it from the checkout::

    git clone https://github.com/taurex-space/taurex4.git
    cd taurex4
    pip install .

For development work, use either Poetry or a direct editable ``pip`` install.
With Poetry::

    poetry install --with dev
    poetry run pip install -e ".[differentiable]"

With pip::

    python -m venv .venv
    . .venv/bin/activate
    python -m pip install -e ".[test]"
    python -m pip install -e ".[lint]"
    python -m pip install -e ".[differentiable]"

The last command is only needed for the gradient-based optimizer.

To verify the install::

    python -c "import taurex; print(taurex.__version__)"

If no errors appeared, the installation succeeded. The ``taurex`` program is
available in the command line::

    taurex

After that, head to :ref:`practical_examples` for a guided first run or the
notebook walkthroughs. See :ref:`differentiable` for a gradient-based
retrieval.

For contributor checks, use::

    pytest
    pre-commit run --all-files --hook-stage=manual

To build the documentation::

    sphinx-build -b html docs docs/_build/html

The output is written to ``docs/_build/html``.

Optional extras
~~~~~~~~~~~~~~~

TauREx uses optional extras for features that are not needed by every run:

- ``differentiable`` installs JAX and ``blackjax`` for the ``laplace``,
  ``nuts``, and ``smc`` samplers.
- ``multinest`` installs ``pymultinest`` for the MultiNest sampler.
- ``biblio`` installs ``pybtex`` for bibliography output.
- ``test`` and ``lint`` install the development tools.

Dependencies
~~~~~~~~~~~~

TauREx is a Python package. The required dependencies are installed
automatically:

- numpy_
- scipy_
- astropy_
- numba_
- configobj_ for parsing input files
- nestle_ for the basic nested sampler
- h5py_ for output
- tabulate_ and click_ for the command-line interface
- numpyro_ and optax_ for the differentiable optimizer

The differentiable extra adds:

- jax_ for the traced, JIT-compiled forward model
- blackjax_ for the ``smc`` sampler

Additional features need their own packages:

- Plotting with ``taurex-plot`` requires matplotlib_
- Retrieval with MultiNest requires pymultinest_
- Retrieval with PolyChord requires pypolychord_
- The dynamic PolyChord version also requires dypolychord_
- Light-curve modelling requires pylightcurve_

Opacities and CIA tables are not bundled with TauREx. Download or generate
them separately and point the ``[Global]`` section of the parameter file at
the directories; the notebooks in :ref:`practical_examples` walk through the
setup.

.. _numpy: https://numpy.org/
.. _scipy: https://scipy.org/
.. _astropy: https://www.astropy.org/
.. _configobj: https://pypi.org/project/configobj/
.. _numba: https://numba.pydata.org/
.. _nestle: https://github.com/kbarbary/nestle
.. _h5py: https://www.h5py.org/
.. _tabulate: https://pypi.org/project/tabulate/
.. _click: https://click.palletsprojects.com/
.. _numpyro: https://num.pyro.ai/
.. _optax: https://optax.readthedocs.io/
.. _jax: https://jax.readthedocs.io/
.. _blackjax: https://blackjax-devs.github.io/blackjax/
.. _pylightcurve: https://pypi.org/project/pylightcurve/
.. _matplotlib: https://matplotlib.org/
.. _pymultinest: https://github.com/JohannesBuchner/PyMultiNest
.. _pypolychord: https://pypi.org/project/pypolychord/
.. _dypolychord: https://github.com/ejhigson/dyPolyChord/
