.. _introduction:

============
Introduction
============

TauREx (Tau Retrieval for Exoplanets) is a fully Bayesian inverse atmospheric
retrieval framework. TauREx 4 is the current generation of the code. It can be
used both as a standalone retrieval program and as a flexible Python library
for atmospheric modelling. The design lets users mix and match components, plug
in their own physics, chemistry, or models, and build workflows with as little
friction as possible.

TauREx 4 keeps the TauREx 3 forward models, component interfaces, parameter-file
syntax, priors, bounds, and HDF5 output. The main addition is
``taurex.differentiability``: a JAX implementation of the transmission forward
model that is traced and JIT-compiled, together with a gradient-based optimizer.
That optimizer locates the posterior mode with L-BFGS and then describes the
posterior with a Laplace approximation, NUTS, or tempered sequential Monte
Carlo. The ``smc`` sampler also returns the Bayesian evidence. See
:ref:`differentiable` for the parameter-file options and the Python interface.

For a broader overview of the project, visit the `TauREx website
<https://taurex.space/>`_. It also links to additional learning material,
including an `interactive tutorial
<https://colab.research.google.com/drive/1RppsquYSrQeHdmjDrwgjrO7DuyQTgJ6O?usp=sharing>`_,
blog posts such as `Learning TauREx in 5 minutes
<https://taurex.space/blog/learning_taurex/>`_, and external resources like
`this tutorial series <https://github.com/Mael-Voyer/TauREx-tutorial>`_.

The aim of TauREx 4 is to make it straightforward for users to bring in their
own physics, models, or chemistry and then perform retrievals with minimal
effort, whether they use nested sampling or the differentiable backend.

For a first hands-on run, continue to :ref:`practical_examples`.
