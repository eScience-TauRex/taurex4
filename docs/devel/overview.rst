========
Overview
========

TauREx 4 follows a simply philosophy:

    *I don't care how you do it, just give it to me!*

A relevant analogy:
We don't really care *how* a temperature profile is computed,
just as long as when we ask for one it gives it to us.

TauREx 4 follow heavily the OOP design to achieve this. Almost everything
is split into building blocks that can be mixed and match and combined
to form a full atmospheric model and retrieval. Each of these building blocks
are a set of *interfaces* or *guarantees* that allow to each part to work together.

.. figure:: _static/Taurex3-framework2.png
   :align: center

   Simple overview of how blocks connect and what they provide

These come in the form of
*abstract* or *skeleton* classes that can be taken and filled out
to form a new block in the TauREx 4 architecture.

Differentiable backend
======================

TauREx 4 also provides ``taurex.differentiability``, a JAX implementation of
the transmission forward model. It keeps the same object graph as the numpy
model: profiles, gases, contributions, priors, and opacity tables are read from
the taurex objects, and only the arithmetic is re-expressed in ``jax.numpy``.

A new component is automatically available to the numpy forward models. To use
it with the differentiable optimizer, it also needs a JAX plan in
``taurex.differentiability.model`` or ``taurex.differentiability.physics``.
The current implementation covers the ``Isothermal`` and ``NPoint``
temperature profiles, ``TaurexChemistry`` with ``ConstantGas``, the
``Absorption``, ``Rayleigh``, ``CIA``, ``FlatMie``, and ``LeeMie``
contributions, and cross-section opacities. Unsupported components raise
``NotImplementedError`` instead of silently using a different model.
