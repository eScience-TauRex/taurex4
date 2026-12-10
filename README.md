# TauREx 4

[![PyPI](https://img.shields.io/pypi/v/taurex.svg)][pypi_]
[![Status](https://img.shields.io/pypi/status/taurex.svg)][status]
[![Python Version](https://img.shields.io/pypi/pyversions/taurex)][python version]
[![License](https://img.shields.io/pypi/l/taurex)][license]

[![Read the documentation at https://taurex4.readthedocs.io/](https://img.shields.io/readthedocs/taurex4/latest.svg?label=Read%20the%20Docs)][read the docs]
[![docs (dev)](https://img.shields.io/badge/docs-%28dev%29-4f6d8a?style=flat-square)][dev-docs]
[![Tests](https://github.com/taurex-space/taurex4/workflows/Tests/badge.svg)][tests]
[![Codecov](https://codecov.io/gh/taurex-space/taurex4/branch/main/graph/badge.svg)][codecov]

[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)][pre-commit]
[![Black](https://img.shields.io/badge/code%20style-black-000000.svg)][black]

[pypi_]: https://pypi.org/project/taurex/
[status]: https://pypi.org/project/taurex/
[python version]: https://pypi.org/project/taurex
[read the docs]: https://taurex4.readthedocs.io/
[dev-docs]: https://taurex-space.github.io/taurex4/
[tests]: https://github.com/taurex-space/taurex4/actions?workflow=Tests
[codecov]: https://app.codecov.io/gh/taurex-space/taurex4
[pre-commit]: https://github.com/pre-commit/pre-commit
[black]: https://github.com/psf/black

TauREx (Tau Retrieval for Exoplanets) is an open-source, fully Bayesian
atmospheric retrieval framework for exoplanets. TauREx 4 is the current
generation of the code: it keeps the modular TauREx 3 architecture and adds a
differentiable JAX implementation of the transmission forward model, together
with gradient-based retrievals that are much cheaper than nested sampling.

The framework lets you mix and match temperature profiles, pressure grids,
chemistries, clouds, opacities, instruments, and forward models. New physics
can be added as a plugin and used from the standalone program without changing
the core code.

## Highlights

- **Forward models.** Transmission, emission, light-curve, and multimodel
  spectra built from interchangeable components.
- **Retrievals.** Nested sampling with `nestle`, MultiNest, PolyChord, and
  dyPolyChord, plus the differentiable `laplace`, `nuts`, and `smc` samplers.
- **Differentiable modelling.** `taurex.differentiability` re-expresses the
  transmission model in `jax.numpy`, JIT-compiles it, and fits it by gradient.
  The `smc` sampler also returns the Bayesian evidence.
- **Plugins.** External packages can add components and optimizers through the
  `taurex.plugins` entry point.
- **Same interface.** Parameter files, priors, bounds, and the HDF5 output
  layout are shared with TauREx 3.

## Installation

Install the released package from [PyPI]:

```console
$ pip install taurex
```

The differentiable backend is an optional extra. It installs JAX and
`blackjax`; `numpyro` and `optax` are already required by TauREx 4:

```console
$ pip install "taurex[differentiable]"
```

`laplace` and `nuts` work on Python 3.10. The `smc` sampler needs Python 3.11
or newer because `blackjax >= 1.7` does.

For development, clone the repository and install it in editable mode:

```console
$ git clone git@github.com:taurex-space/taurex4.git
$ cd taurex4
$ python -m venv .venv
$ . .venv/bin/activate
$ python -m pip install -e ".[test,lint]"
```

Use the project's `.venv` for all development commands. The supported test and
lint commands are described in the [Contributor Guide].

## Usage

Run a model or retrieval from a parameter file:

```console
$ taurex parfile.par
```

A differentiable retrieval uses the same `[Optimizer]` and `[Fitting]`
sections as any other run:

```ini
[Optimizer]
optimizer = jax
sampler = laplace
num_samples = 2000
n_starts = 4
n_scout = 256
```

Set `sampler = nuts` for exact Hamiltonian draws started at the mode, or
`sampler = smc` for tempered sequential Monte Carlo, which also reports the
log evidence. See the [Documentation] for the full option list and for the
Python library interface.

## Documentation

- [User guide](https://taurex4.readthedocs.io/)
- [Practical examples](https://taurex4.readthedocs.io/en/latest/user/practical_examples/index.html)
- [Development guide](https://taurex4.readthedocs.io/en/latest/devel/index.html)
- [Full API reference](https://taurex4.readthedocs.io/en/latest/api/modules.html)

## Contributing

Contributions are very welcome. Bug reports, feature requests, and pull
requests can be opened on the [Issue Tracker]. The supported commands for
tests and linting are documented in the [Contributor Guide].

## Citation

If you use TauREx in your work, please cite the TauREx 3 framework papers and
the papers for the samplers you used. The citation details are in the
[Documentation].

## License

Distributed under the terms of the [BSD license][license].
TauREx 4 is free and open source software.

## Issues

If you encounter any problems, please [file an issue] along with a detailed
description.

<!-- github-only -->

[license]: https://github.com/taurex-space/taurex4/blob/main/LICENSE
[contributor guide]: https://github.com/taurex-space/taurex4/blob/main/CONTRIBUTING.md
[documentation]: https://taurex4.readthedocs.io/en/latest/
[issue tracker]: https://github.com/taurex-space/taurex4/issues
[file an issue]: https://github.com/taurex-space/taurex4/issues
[pip]: https://pip.pypa.io/
[PyPI]: https://pypi.org/
