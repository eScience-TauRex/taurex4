.. toctree::
    :hidden:
    :maxdepth: 2
    :caption: Contents:

    Home <self>
    User Guide <user/index>
    Practical Examples <user/practical_examples/index>
    Development Guide <devel/index>
    Plugin Catalogue <plugins_cata>
    Full API <api/modules>
    Citation <citation>
    Project Page <https://github.com/taurex-space/taurex4/>


TauREx |version| - A differentiable exoplanet retrieval framework
=================================================================

    |image1|

TauREx 4 (Tau Retrieval for Exoplanets) is an open-source,
fully Bayesian inverse atmospheric retrieval framework licensed
under BSDv3.
It aims to make exoplanetary atmosphere modelling and retrievals
fast, easy and flexible.

TauREx 4 keeps the modular TauREx 3 architecture and adds a differentiable
JAX implementation of the transmission forward model. The new
:ref:`differentiable` optimizer fits that model by gradient, then describes
the posterior with a Laplace approximation, NUTS, or tempered sequential
Monte Carlo. The numpy forward models, parameter files, priors, bounds, and
HDF5 output remain unchanged.

TauREx 4 offers a fully customizable framework that allows you
to mix and match atmospheric parameters and add in your own to
perform modelling and retrievals.

For scientists, the standalone ``taurex`` program provides a wealth
of parameters to build forward models, simulate instruments and
perform retrievals.

For developers, TauREx 4 provides a rich library of classes to
build your own programs, and any new atmospheric parameters you
create can be used in the standalone program like it was always there.

If you use TauREx 4 in your work, please see the guide to :ref:`Citations`.

-----------------------------------

What is new in TauREx 4?

- A differentiable transmission model in ``taurex.differentiability``.
- Gradient-based retrievals with the ``jax``, ``laplace``, ``nuts``, and
  ``smc`` optimizer keywords.
- The ``smc`` sampler returns the Bayesian evidence alongside the posterior.
- The same input files, fitting parameters, and output format as TauREx 3.

-----------------------------------

Want to get started?

- Want to install it? Start with :ref:`installation`.
- Want to get hands-on quickly? Go to :ref:`practical_examples`.
- Want a gradient-based retrieval? See :ref:`differentiable`.
- Want to try out the library? See :ref:`library`.

----------------------------------

Looking for more learning material?

- Visit the `TauREx website <https://taurex.space/>`_ for a broader overview of the project.
- Try the `interactive tutorial <https://colab.research.google.com/drive/1RppsquYSrQeHdmjDrwgjrO7DuyQTgJ6O?usp=sharing>`_.
- Read `Learning TauREx in 5 minutes <https://taurex.space/blog/learning_taurex/>`_.
- Explore `this external tutorial series <https://github.com/Mael-Voyer/TauREx-tutorial>`_.

----------------------------------
:Release: |release|

.. |image1| image::  _static/taurex_logo.png
    :align: middle
    :height: 180
