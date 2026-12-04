"""Differentiable JAX port of the TauREx transmission forward model.

The module mirrors the numpy pipeline that
:class:`taurex.model.transmission.TransmissionModel` implements, but every stage
is expressed as ``jax.numpy`` operations, so a single :func:`jax.grad` returns
the gradient of the spectrum with respect to all fitting parameters and
:func:`jax.jit` can compile the whole forward pass into one program.

The taurex objects remain the source of truth: profiles, gases, contributions,
priors and bounds all come from the object graph the input file built, and the
opacity tables are the very same arrays the numpy model uses. Only the
arithmetic is re-expressed in JAX.

Two choices matter for a compiled forward pass, and both are deliberate:

* the flat cloud deck computes a sigmoid edge at each fitted boundary, just
  as the Lee-Mie deck does, instead of selecting a python slice or a discrete
  layer mask: a slice needs concrete integers and would force a re-trace
  whenever the cloud top moves, and a hard mask would make the spectrum jump
  as the boundary crosses a layer. A piecewise-linear overlap removes the jump
  but leaves a slope discontinuity at every boundary, which stalls a gradient
  sampler, so the edge is smoothed over a fraction of a layer;
* the layer state is threaded through with :func:`jax.lax.scan` in
  :mod:`taurex.differentiability.physics` rather than a python loop.

Everything the model reads - pressure grid, opacity tables, binning matrix,
observed spectrum - is static for the lifetime of the object, so it is captured
as a compile-time constant the first time the objective is traced and never
transferred again.
"""

import typing as t

import jax
import jax.numpy as jnp
import numpy as np

from taurex.contributions import AbsorptionContribution
from taurex.contributions import CIAContribution
from taurex.contributions import FlatMieContribution
from taurex.contributions import LeeMieContribution
from taurex.contributions import RayleighContribution
from taurex.core.priors import PriorMode
from taurex.types import get_float_dtype

from . import physics


Array = jax.Array


class GridResampler:
    """Static linear resampling operator along the last axis.

    Reproduces the wavenumber interpolation that
    :meth:`taurex.opacity.opacity.Opacity.opacity` and
    :meth:`taurex.cia.cia.CIA.cia` apply after the temperature and pressure
    interpolation. Both steps are linear, so a table is resampled once at
    construction time and the hot loop only has to interpolate in ``(T, log P)``.

    Parameters
    ----------
    source:
        Native grid of the table

    target:
        Grid to resample onto

    hold:
        When True, targets outside the source range take the nearest endpoint
        value, which is what :func:`numpy.interp` does by default. When False
        they are set to zero, which is the ``opacity_hold`` default of
        :meth:`taurex.opacity.opacity.Opacity.opacity`.

    dtype:
        Floating point dtype of the working arrays

    subset:
        Optional index array selecting the part of ``source`` that the caller
        interpolates over, as ``Opacity.opacity`` does before calling
        :func:`numpy.interp`.

    """

    def __init__(
        self,
        source: np.ndarray,
        target: np.ndarray,
        hold: bool,
        dtype: jnp.dtype,
        subset: t.Optional[np.ndarray] = None,
    ) -> None:
        """Initialise the resampler.

        Parameters
        ----------
        source:
            Native grid of the table

        target:
            Grid to resample onto

        hold:
            Edge behaviour for targets outside the source range

        dtype:
            Floating point dtype of the working arrays

        subset:
            Optional index array selecting part of ``source``

        """
        if subset is not None:
            source = source[subset]
        if source.shape[0] == 0:
            raise ValueError(
                "Cannot resample onto the working wavenumber grid: no table "
                "points fall inside it"
            )

        self.identity = np.array_equal(source, target)
        self.hold = hold
        if self.identity:
            return
        if source.shape[0] < 2:
            raise ValueError("Cannot interpolate from a single table point")

        upper = np.searchsorted(source, target, side="left")
        upper = np.clip(upper, 1, source.shape[0] - 1)
        lower = upper - 1
        weight = (target - source[lower]) / (source[upper] - source[lower])

        self._lower = jnp.asarray(lower, dtype=jnp.int32)
        self._upper = jnp.asarray(upper, dtype=jnp.int32)
        self._weight = jnp.asarray(weight, dtype=dtype)
        self._below = jnp.asarray(target < source[0])
        self._above = jnp.asarray(target > source[-1])

        # The same indices and weights in numpy. Tables are resampled before
        # they ever become device arrays, so that a table with many wavenumber
        # points is never copied over in full just to be reduced onto the
        # working grid.
        self._np_lower = lower.astype(np.intp)
        self._np_upper = upper.astype(np.intp)
        self._np_weight = weight
        self._np_below = target < source[0]
        self._np_above = target > source[-1]

    def apply_numpy(self, values: np.ndarray) -> np.ndarray:
        """Resample ``values`` along its last axis in numpy.

        Same interpolation as :func:`apply`, on a plain array. Used while
        building the model, where the tables are still host arrays.

        Parameters
        ----------
        values:
            Array whose last axis is the source grid

        Returns
        -------
        :obj:`numpy.ndarray`
            Array whose last axis is the target grid

        """
        if self.identity:
            return values

        weight = self._np_weight.reshape((1,) * (values.ndim - 1) + (-1,))
        lower = np.take(values, self._np_lower, axis=-1)
        upper = np.take(values, self._np_upper, axis=-1)
        result = lower + weight * (upper - lower)

        shape = (1,) * (values.ndim - 1) + (-1,)
        if self.hold:
            low_fill = np.broadcast_to(values[..., :1], result.shape)
            high_fill = np.broadcast_to(values[..., -1:], result.shape)
        else:
            low_fill = np.zeros_like(result)
            high_fill = np.zeros_like(result)

        result = np.where(self._np_below.reshape(shape), low_fill, result)
        return np.where(self._np_above.reshape(shape), high_fill, result)

    def apply(self, values: Array) -> Array:
        """Resample ``values`` along its last axis.

        Parameters
        ----------
        values:
            Array whose last axis is the source grid

        Returns
        -------
        :obj:`jax.Array`
            Array whose last axis is the target grid

        """
        if self.identity:
            return values

        weight = self._weight.reshape((1,) * (values.ndim - 1) + (-1,))
        lower = jnp.take(values, self._lower, axis=-1)
        upper = jnp.take(values, self._upper, axis=-1)
        result = lower + weight * (upper - lower)

        shape = (1,) * (values.ndim - 1) + (-1,)
        if self.hold:
            low_fill = jnp.broadcast_to(values[..., :1], result.shape)
            high_fill = jnp.broadcast_to(values[..., -1:], result.shape)
        else:
            low_fill = jnp.zeros_like(result)
            high_fill = jnp.zeros_like(result)

        result = jnp.where(self._below.reshape(shape), low_fill, result)
        return jnp.where(self._above.reshape(shape), high_fill, result)


def interp_temperature(
    x_low: Array,
    x_high: Array,
    temperature: Array,
    temperature_min: Array,
    temperature_max: Array,
    mode: str,
) -> Array:
    """Interpolate the temperature axis with the table's own interpolation mode.

    Parameters
    ----------
    x_low, x_high:
        Values at ``temperature_min`` and ``temperature_max``

    temperature:
        Coordinate to interpolate to

    temperature_min, temperature_max:
        Bounding temperature grid points

    mode:
        ``linear`` or ``exp``

    Returns
    -------
    :obj:`jax.Array`
        Interpolated values

    """
    if mode == "linear":
        return physics.interp_lin(
            x_low, x_high, temperature, temperature_min, temperature_max
        )
    if mode == "exp":
        return physics.interp_exp_only(
            x_low, x_high, temperature, temperature_min, temperature_max
        )
    raise ValueError(f"Unknown interpolation mode {mode}")


class OpacityInterpolator:
    """Differentiable bilinear interpolation of an opacity table.

    Port of
    :meth:`taurex.opacity.interpolateopacity.InterpolatingOpacity.interp_bilinear_grid`
    for every layer at once. The ``searchsorted`` indices that select the
    bracketing grid points are integer valued and carry no gradient, so they
    are detached and the gradient flows through the interpolation weights
    instead.

    Parameters
    ----------
    table:
        Cross-section table in cm^2, shape ``(np, nt, nwn)``, already resampled
        onto the working wavenumber grid

    temperature_grid:
        Temperature grid in K

    pressure_grid:
        Pressure grid in Pa

    mode:
        ``linear`` or ``exp`` temperature interpolation direction

    """

    def __init__(
        self,
        table: Array,
        temperature_grid: Array,
        pressure_grid: Array,
        mode: str,
    ) -> None:
        """Initialise the interpolator.

        Parameters
        ----------
        table:
            Cross-section table in cm^2, already resampled onto the working grid

        temperature_grid:
            Temperature grid in K

        pressure_grid:
            Pressure grid in Pa

        mode:
            ``linear`` or ``exp`` temperature interpolation

        """
        self.table = table
        self.temperature_grid = temperature_grid
        self.log_pressure_grid = jnp.log10(pressure_grid)
        self.mode = mode

    def __call__(self, temperature: Array, log_pressure: Array) -> Array:
        """Interpolate to ``temperature`` and ``log_pressure`` per layer.

        Parameters
        ----------
        temperature:
            Temperature at each layer in K, shape ``(nlayers,)``

        log_pressure:
            Base-10 logarithm of the pressure at each layer, shape
            ``(nlayers,)``

        Returns
        -------
        :obj:`jax.Array`
            Cross-sections in m^2, shape ``(nlayers, nwn)``

        """
        t_low, t_high = physics.find_closest_pair(self.temperature_grid, temperature)
        p_low, p_high = physics.find_closest_pair(self.log_pressure_grid, log_pressure)

        over_pressure = log_pressure >= self.log_pressure_grid[-1]
        over_temperature = temperature >= self.temperature_grid[-1]
        under_pressure = log_pressure < self.log_pressure_grid[0]
        under_temperature = temperature < self.temperature_grid[0]

        t_col = temperature[:, None]
        p_col = log_pressure[:, None]

        def interpolate(t_low: Array, t_high: Array, p_low: Array, p_high: Array):
            """Interpolate on the four corners the index pairs select."""
            q11 = self.table[p_low, t_low]
            q12 = self.table[p_low, t_high]
            q21 = self.table[p_high, t_low]
            q22 = self.table[p_high, t_high]

            t_min = self.temperature_grid[t_low][:, None]
            t_max = self.temperature_grid[t_high][:, None]
            p_min = self.log_pressure_grid[p_low][:, None]
            p_max = self.log_pressure_grid[p_high][:, None]

            if self.mode == "linear":
                return physics.interp_bilin(
                    q11, q12, q21, q22, t_col, t_min, t_max, p_col, p_min, p_max
                )
            if self.mode == "exp":
                return physics.interp_exp_and_lin(
                    q11, q12, q21, q22, t_col, t_min, t_max, p_col, p_min, p_max
                )
            raise ValueError(f"Unknown interpolation mode {self.mode}")

        def mask(flag: Array) -> Array:
            return flag[:, None]

        if self.mode == "linear":
            # Past the edge of the grid one axis is pinned to the last or first
            # entry and the other keeps its dependence, exactly as
            # interp_temp_only / interp_pressure_only do. Pinning both
            # bracketing indices of an axis to one entry makes that axis'
            # interpolation weight vanish, so a clamped pair of indices
            # reproduces those branches instead of evaluating four more
            # interpolations whose results are then discarded by `where`.
            # The four cases are tried in the order of the numpy cascade, so a
            # layer that is out of range in both axes keeps the extrapolation
            # in the other axis that the cascade performs.
            last_t = self.temperature_grid.shape[0] - 1
            last_p = self.log_pressure_grid.shape[0] - 1
            pin_p_max = over_pressure
            pin_t_max = ~pin_p_max & over_temperature
            pin_p_min = ~pin_p_max & ~pin_t_max & under_pressure
            pin_t_min = ~pin_p_max & ~pin_t_max & ~pin_p_min & under_temperature

            t_low = jnp.where(pin_t_max, last_t, jnp.where(pin_t_min, 0, t_low))
            t_high = jnp.where(pin_t_max, last_t, jnp.where(pin_t_min, 0, t_high))
            p_low = jnp.where(pin_p_max, last_p, jnp.where(pin_p_min, 0, p_low))
            p_high = jnp.where(pin_p_max, last_p, jnp.where(pin_p_min, 0, p_high))

            result = interpolate(t_low, t_high, p_low, p_high)
            # The two corners of the grid are single values rather than one
            # dimensional interpolations and override the clamped result.
            result = jnp.where(
                mask(over_pressure & over_temperature), self.table[-1, -1], result
            )
            result = jnp.where(
                mask(under_pressure & under_temperature),
                jnp.zeros_like(result),
                result,
            )
            return result / 10000.0

        if self.mode != "exp":
            raise ValueError(f"Unknown interpolation mode {self.mode}")

        bilinear = interpolate(t_low, t_high, p_low, p_high)
        t_min = self.temperature_grid[t_low][:, None]
        t_max = self.temperature_grid[t_high][:, None]
        p_min = self.log_pressure_grid[p_low][:, None]
        p_max = self.log_pressure_grid[p_high][:, None]

        # The exponential interpolation divides by the temperature and pressure
        # spans, so a pinned axis cannot be expressed by clamping its indices
        # and the branches are evaluated explicitly.
        def temperature_branch(pressure_index: int) -> Array:
            return interp_temperature(
                self.table[pressure_index, t_low],
                self.table[pressure_index, t_high],
                t_col,
                t_min,
                t_max,
                self.mode,
            )

        def pressure_branch(temperature_index: int) -> Array:
            return physics.interp_lin(
                self.table[p_low, temperature_index],
                self.table[p_high, temperature_index],
                p_col,
                p_min,
                p_max,
            )

        over_pressure_value = temperature_branch(-1)
        over_temperature_value = pressure_branch(-1)
        under_pressure_value = temperature_branch(0)
        under_temperature_value = pressure_branch(0)

        result = jnp.where(mask(over_pressure), over_pressure_value, bilinear)
        result = jnp.where(mask(over_temperature), over_temperature_value, result)
        result = jnp.where(mask(under_pressure), under_pressure_value, result)
        result = jnp.where(mask(under_temperature), under_temperature_value, result)
        result = jnp.where(
            mask(under_pressure & under_temperature),
            jnp.zeros_like(result),
            result,
        )
        result = jnp.where(
            mask(over_pressure & over_temperature), self.table[-1, -1], result
        )
        return result / 10000.0


class ThermalState:
    """Layer-by-layer quantities that the contributions depend on.

    Parameters
    ----------
    temperature:
        Temperature at each layer in K

    pressure:
        Pressure at each layer in Pa

    density:
        Number density at each layer in m^-3

    mix:
        Mixing ratio profile of each molecule

    n_wavenumbers:
        Size of the working wavenumber grid

    """

    def __init__(
        self,
        temperature: Array,
        pressure: Array,
        density: Array,
        mix: t.Dict[str, Array],
        n_wavenumbers: int,
    ) -> None:
        """Initialise the layer state.

        Parameters
        ----------
        temperature:
            Temperature at each layer in K

        pressure:
            Pressure at each layer in Pa

        density:
            Number density at each layer in m^-3

        mix:
            Mixing ratio profile of each molecule

        n_wavenumbers:
            Size of the working wavenumber grid

        """
        self.temperature = temperature
        self.pressure = pressure
        self.log_pressure = jnp.log10(pressure)
        self.density = density
        self.mix = mix
        self.n_wavenumbers = n_wavenumbers


class ContributionPlan:
    """Base class for a differentiable contribution."""

    name: str = "Contribution"
    density_power: int = 1

    def sigma(
        self,
        values: t.Dict[str, Array],
        thermal: ThermalState,
    ) -> t.Optional[Array]:
        """Cross-section of this contribution, before the density weighting.

        Parameters
        ----------
        values:
            Physical parameter values

        thermal:
            Layer quantities

        Returns
        -------
        :obj:`jax.Array` or None
            Cross-sections in m^2, shape ``(nlayers, nwn)``, or None when the
            contribution is inactive

        """
        raise NotImplementedError


class AbsorptionPlan(ContributionPlan):
    """Molecular absorption from cross-section opacities."""

    name = "Absorption"

    def __init__(self, terms: t.List[t.Tuple[str, OpacityInterpolator]]) -> None:
        """Initialise the plan.

        Parameters
        ----------
        terms:
            Molecule name and its opacity interpolator, per active gas

        """
        self._terms = terms

    def sigma(self, values, thermal):
        """Sum the absorption cross-section of every active gas."""
        sigma = None
        for gas, interpolator in self._terms:
            gas_sigma = interpolator(thermal.temperature, thermal.log_pressure)
            gas_sigma = gas_sigma * thermal.mix[gas][:, None]
            sigma = gas_sigma if sigma is None else sigma + gas_sigma
        return sigma


class RayleighPlan(ContributionPlan):
    """Rayleigh scattering, whose cross-section only depends on wavenumber."""

    name = "Rayleigh"

    def __init__(self, terms: t.List[t.Tuple[str, Array]]) -> None:
        """Initialise the plan.

        Parameters
        ----------
        terms:
            Molecule name and its wavenumber dependent cross-section

        """
        self._terms = terms

    def sigma(self, values, thermal):
        """Sum the abundance weighted Rayleigh cross-section of each gas."""
        sigma = None
        for gas, gas_sigma in self._terms:
            term = gas_sigma[None, :] * thermal.mix[gas][:, None]
            sigma = term if sigma is None else sigma + term
        return sigma


class CiaPlan(ContributionPlan):
    """Collision induced absorption, weighted by the product of pair abundances."""

    name = "CIA"
    density_power = 2

    def __init__(self, terms: t.List[t.Tuple[str, str, Array, Array]]) -> None:
        """Initialise the plan.

        Parameters
        ----------
        terms:
            Molecule pair and its temperature dependent cross-section table

        """
        self._terms = terms

    def sigma(self, values, thermal):
        """Sum the pair density weighted CIA cross-section of every pair."""
        sigma = None
        for pair_one, pair_two, temperature_grid, table in self._terms:
            low, high = physics.find_closest_pair(temperature_grid, thermal.temperature)
            sigma_cia = physics.interp_lin(
                table[low],
                table[high],
                thermal.temperature[:, None],
                temperature_grid[low][:, None],
                temperature_grid[high][:, None],
            )
            # HitranCIA.interp_linear_grid pins the cross-section to the end of
            # the temperature grid instead of extrapolating.
            over = (thermal.temperature > temperature_grid[-1])[:, None]
            under = (thermal.temperature < temperature_grid[0])[:, None]
            sigma_cia = jnp.where(over, table[-1], sigma_cia)
            sigma_cia = jnp.where(under, table[0], sigma_cia)

            factor = (thermal.mix[pair_one] * thermal.mix[pair_two])[:, None]
            term = sigma_cia * factor
            sigma = term if sigma is None else sigma + term
        return sigma


def _log_boundary(
    atmosphere: "Atmosphere",
    values: t.Dict[str, Array],
    name: str,
    fallback: t.Optional[Array] = None,
) -> t.Optional[Array]:
    """Log10 pressure of an optional cloud deck boundary.

    A negative or missing value means the input file left the boundary unset.
    In that case ``fallback`` is returned, which may be None for a plan that
    has a better answer for an unset boundary than a number.

    Parameters
    ----------
    atmosphere:
        The atmosphere the plan belongs to, used to read parameter values

    values:
        Physical parameter values

    name:
        Name of the boundary pressure parameter

    fallback:
        Log10 pressure to use when the parameter is unset

    Returns
    -------
    :obj:`jax.Array` or None
        Log10 boundary pressure

    """
    current = atmosphere._all_params[name][2]()
    if current is None or current < 0:
        return fallback
    return jnp.log10(atmosphere._value(values, name))


class FlatMiePlan(ContributionPlan):
    """Flat, grey absorption between two pressures.

    The numpy plan weights each layer by its overlap with the deck, selected by a
    hard layer mask. The overlap alone is continuous but piecewise linear in the
    deck top, and its slope jumps at every layer boundary; combined with the mask
    that made the spectrum piecewise linear in ``flat_topP`` and stalled the
    gradient samplers. This plan replaces both with a sigmoid edge at each
    boundary, exactly as :class:`LeeMiePlan` does, so the fitted top has a
    continuous derivative while the layer fraction is preserved. The sigmoid
    width is :attr:`smooth_width_in_layers`, and the forward value matches the
    numpy overlap to better than a thousandth.

    Parameters
    ----------
    atmosphere:
        The atmosphere the plan belongs to, used to read parameter values

    pressure_levels:
        Pressure level boundaries in Pa

    """

    name = "FlatMie"

    #: Width of the smoothed cloud-deck edge, in units of one layer of the
    #: log10 pressure grid. The numpy plan multiplies each layer's overlap with
    #: the deck by a hard layer mask, and the overlap itself is piecewise linear
    #: in the deck top: together they make the spectrum piecewise linear in
    #: ``flat_topP``, with a slope jump at every layer boundary. The 4 Dec run
    #: found a smooth gradient at only 4 of 1011 prior draws for that reason.
    #: Each edge is a sigmoid of this width instead, as in
    #: :class:`LeeMiePlan`; at ``0.125`` layers the layer outside the deck gets
    #: ``sigmoid(-8) = 3e-4`` of the cross-section, so the forward value stays
    #: within a thousandth of the numpy overlap while the boundary is smooth.
    smooth_width_in_layers = 0.125

    def __init__(self, atmosphere: "Atmosphere", pressure_levels: np.ndarray) -> None:
        """Initialise the plan.

        Parameters
        ----------
        atmosphere:
            The atmosphere the plan belongs to, used to read parameter values

        pressure_levels:
            Pressure level boundaries in Pa

        """
        self._atmosphere = atmosphere
        # Built once here: the numpy code flips this grid inside the forward
        # pass, which a traced function cannot do to a closed over array.
        levels = np.log10(
            np.asarray(pressure_levels, dtype=get_float_dtype())
        )[::-1]
        if levels.shape[0] > 1:
            spacing = float(np.median(np.abs(np.diff(levels))))
        else:
            spacing = 1.0
        self._width = max(self.smooth_width_in_layers * spacing, 1e-6)
        self._log_levels = jnp.asarray(levels, dtype=atmosphere.dtype)
        self._log_min = jnp.min(self._log_levels)
        self._log_max = jnp.max(self._log_levels)

    def sigma(self, values, thermal):
        """Cross-section of the cloud deck."""
        read = self._atmosphere._value
        # A negative boundary means "not set", in which case the deck reaches
        # the surface or the top of the atmosphere.
        top = self._boundary(values, "flat_topP", self._fallback_surface())
        bottom = self._boundary(values, "flat_bottomP", self._fallback_top())
        low = jnp.minimum(top, bottom)
        high = jnp.maximum(top, bottom)

        # Soft replacement for the boolean pressure window of the numpy plan.
        # Each factor is one inside the deck and decays across one boundary, so
        # the product is the window; being sigmoids they give a fitted boundary
        # a continuous derivative, which the piecewise-linear overlap does not.
        # The layer grid is the traced one the numpy model uses, so this is also
        # a midpoint rule for the overlap and needs no renormalisation.
        log_pressure = thermal.log_pressure
        window = jax.nn.sigmoid((high - log_pressure) / self._width)
        window = window * jax.nn.sigmoid((log_pressure - low) / self._width)

        sigma = window[:, None] * read(values, "flat_mix_ratio")
        return sigma

    def _fallback_surface(self) -> Array:
        """Log10 pressure of the bottom of the atmosphere."""
        return self._log_min

    def _fallback_top(self) -> Array:
        """Log10 pressure of the top of the atmosphere."""
        return self._log_max

    def _boundary(self, values, name: str, fallback: Array) -> Array:
        """Log10 pressure of a cloud deck boundary.

        Parameters
        ----------
        values:
            Physical parameter values

        name:
            Name of the boundary pressure parameter

        fallback:
            Log10 pressure to use when the parameter is unset

        Returns
        -------
        :obj:`jax.Array`
            Log10 boundary pressure

        """
        return _log_boundary(self._atmosphere, values, name, fallback)


class LeeMiePlan(ContributionPlan):
    r"""Mie scattering after Lee et al. 2013 inside a pressure window.

    Port of
    :meth:`taurex.contributions.leemie.LeeMieContribution.prepare_each`. The
    cross-section is the Lee parametrisation

    .. math::

        \sigma_\mathrm{mie} = \frac{5}{Q_\mathrm{ext} x^{-4} + x^{0.2}}
        \pi a^2, \qquad x = \frac{2 \pi a}{\lambda},

    weighted by the particle number density, so the plan carries its own
    normalisation and :attr:`density_power` is zero.

    The numpy code multiplies the cross-section by a boolean mask that is one
    between the two deck boundaries. A comparison against a traced pressure has
    no gradient, so the mask is replaced here by the product of two sigmoids in
    :math:`\log_{10} P`, one at each boundary. Their width is
    :attr:`width_in_layers` layers of the pressure grid. For a boundary that
    falls midway between two layer centres the sigmoid gives 0.88 to the layer
    inside it and 0.12 to the layer outside, so the pair carries the column the
    step function selects and the deviation one layer further in is 2.5e-3. A
    boundary the input leaves unset contributes a factor of exactly one, as in
    the numpy mask.

    Parameters
    ----------
    atmosphere:
        The atmosphere the plan belongs to, used to read parameter values

    pressure_centres:
        Pressure at each layer centre in Pa, as the numpy contribution uses it

    wavenumbers:
        Working wavenumber grid in cm^-1

    """

    name = "LeeMie"
    density_power = 0

    #: Width of each sigmoid, in units of one layer of the log10 pressure grid.
    #: A boundary midway between two centres leaves the layer outside it with
    #: ``exp(-0.5 / width_in_layers)`` of the cross-section.
    width_in_layers = 0.25

    def __init__(
        self,
        atmosphere: "Atmosphere",
        pressure_centres: np.ndarray,
        wavenumbers: Array,
    ) -> None:
        """Initialise the plan.

        Parameters
        ----------
        atmosphere:
            The atmosphere the plan belongs to, used to read parameter values

        pressure_centres:
            Pressure at each layer centre in Pa

        wavenumbers:
            Working wavenumber grid in cm^-1

        """
        self._atmosphere = atmosphere
        self._wavenumbers = wavenumbers

        log_centres = np.log10(np.asarray(pressure_centres, dtype=get_float_dtype()))
        if log_centres.shape[0] > 1:
            spacing = float(np.median(np.abs(np.diff(np.sort(log_centres)))))
        else:
            spacing = 1.0
        self._width = self.width_in_layers * spacing if spacing > 0.0 else 0.25

    def sigma(self, values, thermal):
        """Cross-section of the cloud deck, in m^2."""
        # An unset boundary leaves the deck open at that end: the numpy mask
        # then includes every layer up to the end of the grid, so the
        # corresponding factor is exactly one here rather than a sigmoid
        # centred on the last layer.
        top = _log_boundary(self._atmosphere, values, "lee_mie_topP")
        bottom = _log_boundary(self._atmosphere, values, "lee_mie_bottomP")

        log_pressure = thermal.log_pressure
        mask = jnp.ones_like(log_pressure)
        if bottom is not None and top is not None:
            # Soft replacement for the boolean pressure window of the numpy
            # contribution. Each factor is one inside the deck and goes to zero
            # across one boundary, so the product is the window; being sigmoids
            # they also give a fitted boundary a gradient.
            low = jnp.minimum(top, bottom)
            high = jnp.maximum(top, bottom)
            mask = jax.nn.sigmoid((high - log_pressure) / self._width)
            mask = mask * jax.nn.sigmoid((log_pressure - low) / self._width)
        elif bottom is not None:
            mask = jax.nn.sigmoid((bottom - log_pressure) / self._width)
        elif top is not None:
            mask = jax.nn.sigmoid((log_pressure - top) / self._width)

        radius = self._atmosphere._value(values, "lee_mie_radius")
        q_ext = self._atmosphere._value(values, "lee_mie_q")
        mix = self._atmosphere._value(values, "lee_mie_mix_ratio")

        # 1e4 / wavenumber is the wavelength in um, so the size parameter is
        # built on the wavenumber axis alone and only the nwn values are
        # exponentiated, not the whole (nlayers, nwn) grid.
        x = 2.0 * jnp.pi * radius * self._wavenumbers / 1e4
        extinction = 5.0 / (q_ext * x ** (-4.0) + x**0.2)
        sigma_mie = extinction * jnp.pi * (radius * 1e-6) ** 2

        return (sigma_mie * mix)[None, :] * mask[:, None]


class Atmosphere:
    """Differentiable forward pass of a 1D transmission atmosphere."""

    def __init__(
        self,
        model,
        observed=None,
        fit_params: t.Optional[t.Sequence[t.Any]] = None,
        dtype: jnp.dtype = jnp.float64,
    ) -> None:
        """Initialise the differentiable atmosphere.

        Parameters
        ----------
        model:
            A taurex forward model; it is built and initialised by this
            constructor, so it does not need to be prepared beforehand

        observed:
            Observation used for the binning and the chi-squared

        fit_params:
            Fitting parameters that will be varied. Each needs a ``name``, a
            ``fit_prior`` and ``bounds``, which
            :class:`taurex.optimizer.optimizer.FitParam` provides. When None,
            every parameter flagged ``to_fit`` in the model and observation is
            used.

        dtype:
            Floating point dtype to use. The package enables JAX's 64 bit mode
            on import, so this is ``float64`` by default and matches the numpy
            model.

        """
        self.dtype = dtype

        self.model = model
        self.observed = observed

        if not model.built:
            model.build()
        model.initialize_profiles()

        self._collect_parameters(model, observed, fit_params)
        self._build_geometry()
        self._build_observation()
        self._build_opacities()
        self._build_contributions()

    @property
    def observation(self) -> t.Optional[Array]:
        """Observed spectrum the likelihood is built against, in JAX arrays."""
        return self._data

    @property
    def errors(self) -> t.Optional[Array]:
        """Per-bin uncertainty of the observation, in JAX arrays."""
        return self._error

    @property
    def binning_matrix(self) -> t.Optional[Array]:
        """Linear binning operator, or None when the model is on the native grid."""
        return self._binning_matrix

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def _collect_parameters(self, model, observed, fit_params) -> None:
        """Record every fitting parameter and which ones will be varied."""
        self._all_params: t.Dict[str, t.Any] = {}
        for source in (model, observed):
            if source is None:
                continue
            for name, param in source.fittingParameters.items():
                self._all_params[name] = param

        if fit_params is None:
            self.parameter_names = [
                name for name, param in self._all_params.items() if param[5]
            ]
        else:
            self.parameter_names = [p.name for p in fit_params]

        self._index = {name: i for i, name in enumerate(self.parameter_names)}

        self._priors: t.Dict[str, t.Any] = {}
        if fit_params is not None:
            for param in fit_params:
                self._priors[param.name] = param.fit_prior

    def _frozen(self, name: str) -> Array:
        """Current value of a parameter that is not being fitted."""
        return physics.as_array(self._all_params[name][2](), dtype=self.dtype)

    def _prior(self, name: str):
        """Prior object of a fitted parameter."""
        from taurex.core.priors import LogUniform
        from taurex.core.priors import Uniform

        if name in self._priors:
            return self._priors[name]
        mode = self._all_params[name][4]
        bounds = self._all_params[name][6]
        if mode == "log":
            return LogUniform(lin_bounds=bounds)
        return Uniform(bounds=bounds)

    def _parameters(self, theta: Array) -> t.Dict[str, Array]:
        """Map the fitted vector onto named physical parameters.

        Parameters
        ----------
        theta:
            Fitted parameters in prior space: linear for linear parameters and
            base-10 logarithm for parameters whose mode is ``log``

        Returns
        -------
        :obj:`dict` of str to :obj:`jax.Array`
            Physical parameter values

        """
        values: t.Dict[str, Array] = {}
        for name, index in self._index.items():
            raw = theta[index]
            prior = self._prior(name)
            mode = getattr(prior, "priorMode", PriorMode.LINEAR)
            values[name] = 10**raw if mode is PriorMode.LOG else raw
        return values

    def _value(self, values: t.Dict[str, Array], name: str) -> Array:
        """Value of a parameter, fitted or frozen."""
        if name in values:
            return values[name]
        return self._frozen(name)

    def _node_pressure(
        self, values: t.Dict[str, Array], name: str, fallback: float
    ) -> Array:
        """Pressure of a temperature profile node.

        The node pressures are optional: when the input file leaves them out
        the profile falls back to the first and last layer centre, which is
        what :meth:`taurex.data.profiles.temperature.npoint.NPoint.profile`
        does. A negative value also means "not set".

        Parameters
        ----------
        values:
            Physical parameter values

        name:
            Name of the node pressure parameter

        fallback:
            Layer centre pressure to use when the node is unset

        Returns
        -------
        :obj:`jax.Array`
            Node pressure in Pa

        """
        if self._has(name):
            current = self._all_params[name][2]()
            if current is not None and current >= 0:
                return self._value(values, name)
        return physics.as_array(fallback, dtype=self.dtype)

    def _build_geometry(self) -> None:
        """Cache the pressure grid, planet constants and the working grid."""
        from taurex.constants import MJUP
        from taurex.constants import RJUP
        from taurex.util import clip_native_to_wngrid

        model = self.model
        pressure = model.pressure

        self._pressure_levels = np.asarray(
            pressure.pressure_profile_levels, dtype=get_float_dtype()
        )
        self._n_layers = model.nLayers
        self._p_levels = physics.as_array(self._pressure_levels, dtype=self.dtype)
        self._p_centres_np = np.asarray(
            pressure.pressure_profile, dtype=get_float_dtype()
        )
        self._p_centres = physics.as_array(self._p_centres_np, dtype=self.dtype)

        self._r_jup = RJUP
        self._m_jup = MJUP
        self._star_radius = model.star.radius

        native_grid = np.asarray(model.nativeWavenumberGrid)
        if self.observed is not None:
            native_grid = clip_native_to_wngrid(
                native_grid, self.observed.wavenumberGrid
            )

        self.wngrid = native_grid
        self._n_wavenumbers = native_grid.shape[0]

        chemistry = model.chemistry
        self._mix_names = set(chemistry.gases)
        # Active and inactive gases in the order the numpy chemistry reports
        # them, so a batched profile band lines up with compute_error.
        self._active_names = list(chemistry.activeGases)
        self._inactive_names = list(chemistry.inactiveGases)

    def _build_observation(self) -> None:
        """Build the binning operator and cache the observed spectrum."""
        if self.observed is None:
            self.binning = None
            self._binning_matrix = None
            self._data = None
            self._error = None
            self._log_normalisation = 0.0
            return

        from taurex.binning import FluxBinner
        from taurex.binning import NativeBinner

        binner = self.observed.create_binner()
        supported = (FluxBinner, NativeBinner)
        if not isinstance(binner, supported):
            raise NotImplementedError(
                "The differentiable model can only bin with "
                + ", ".join(cls.__name__ for cls in supported)
                + f", got {type(binner).__name__}"
            )
        self.binning = binner

        self._data = physics.as_array(self.observed.spectrum.ravel(), dtype=self.dtype)
        self._error = physics.as_array(self.observed.errorBar.ravel(), dtype=self.dtype)
        # Fixed for the lifetime of the object, so the normalisation of the
        # likelihood is folded into a python float here instead of being
        # recomputed inside every traced evaluation.
        error = np.asarray(self.observed.errorBar.ravel(), dtype=get_float_dtype())
        self._log_normalisation = float(
            np.sum(np.log(error)) + error.shape[0] * 0.5 * np.log(2.0 * np.pi)
        )

        if isinstance(binner, NativeBinner):
            self._binning_matrix = None
        else:
            self._binning_matrix = physics.as_array(
                self._overlap_matrix(binner), dtype=self.dtype
            )

    def _overlap_matrix(self, binner) -> np.ndarray:
        """Weights of the linear binning operator.

        Reproduces the overlap integral of
        :meth:`taurex.binning.fluxbinner.FluxBinner.bindown` as one matrix. It
        is linear in the input spectrum with weights that only depend on the
        static grids, which is what lets a differentiable fit run at the
        observation resolution instead of the native resolution.

        Parameters
        ----------
        binner:
            Binner to reproduce

        Returns
        -------
        :obj:`numpy.ndarray`
            Matrix of shape ``(nbins, nwn)``

        """
        from taurex.util import compute_bin_edges

        centres = np.asarray(self.observed.wavenumberGrid, dtype=get_float_dtype())
        widths = np.asarray(self.observed.binWidths, dtype=get_float_dtype())

        order = np.argsort(centres)
        centres = centres[order]
        widths = widths[order]

        bin_min = centres - widths / 2
        bin_max = centres + widths / 2

        native_edges = compute_bin_edges(self.wngrid)[0]
        native_min = native_edges[:-1]
        native_max = native_edges[1:]

        overlap = np.minimum(bin_max[:, None], native_max[None, :]) - np.maximum(
            bin_min[:, None], native_min[None, :]
        )
        overlap = np.clip(overlap, 0.0, None)
        total = overlap.sum(axis=1, keepdims=True)
        return np.divide(overlap, total, out=np.zeros_like(overlap), where=total > 0)

    def _resample_table(
        self,
        table: np.ndarray,
        source: np.ndarray,
        hold: t.Optional[bool] = None,
        subset: t.Optional[np.ndarray] = None,
    ) -> Array:
        """Resample a table onto the working wavenumber grid.

        The interpolation is done on the host array and only the resampled
        result is handed to JAX. Resampling after the conversion would copy
        the whole table into a device buffer twice - once for the table and
        once for the gather - for a result that is usually far smaller than
        the table it came from.

        Parameters
        ----------
        table:
            Table whose last axis is ``source``

        source:
            Native wavenumber grid of the table

        hold:
            Edge behaviour, see :class:`GridResampler`

        subset:
            Optional index array restricting ``source`` before interpolating

        Returns
        -------
        :obj:`jax.Array`
            Table resampled onto :attr:`wngrid`

        """
        resampler = GridResampler(
            source,
            self.wngrid,
            hold=self._hold if hold is None else hold,
            dtype=self.dtype,
            subset=subset,
        )
        if subset is not None:
            table = table[..., subset]
        return physics.as_array(resampler.apply_numpy(table), dtype=self.dtype)

    def _build_opacities(self) -> None:
        """Load the cross-section tables and resample them once."""
        from taurex.cache import GlobalCache
        from taurex.cache import OpacityCache

        if GlobalCache()["opacity_method"] == "ktables":
            raise NotImplementedError(
                "The differentiable model only implements cross-section "
                "opacities. Remove opacity_method = ktables from the input, or "
                "stay with the numpy model."
            )

        self._hold = bool(GlobalCache()["opacity_hold"])
        cache = OpacityCache()
        self._interpolators: t.Dict[str, OpacityInterpolator] = {}

        for gas in self.model.chemistry.activeGases:
            opacity = cache[gas]
            source = np.asarray(opacity.wavenumberGrid, dtype=get_float_dtype())
            # Opacity.opacity() first keeps only the table points that fall
            # inside the requested grid and then interpolates over that subset.
            subset = np.where(
                (source >= self.wngrid.min()) & (source <= self.wngrid.max())
            )[0]
            table = np.asarray(opacity.xsecGrid, dtype=get_float_dtype())
            self._interpolators[gas] = OpacityInterpolator(
                self._resample_table(table, source, subset=subset),
                physics.as_array(
                    np.asarray(opacity.temperatureGrid, dtype=get_float_dtype()),
                    dtype=self.dtype,
                ),
                physics.as_array(
                    np.asarray(opacity.pressureGrid, dtype=get_float_dtype()),
                    dtype=self.dtype,
                ),
                opacity._interp_mode,
            )

    def _build_contributions(self) -> None:
        """Translate each taurex contribution into a differentiable plan."""
        self._plans: t.List[ContributionPlan] = []
        for contribution in sorted(
            self.model.contribution_list, key=lambda item: item.order
        ):
            if isinstance(contribution, AbsorptionContribution):
                self._plans.append(self._absorption_plan())
            elif isinstance(contribution, RayleighContribution):
                self._plans.append(self._rayleigh_plan())
            elif isinstance(contribution, CIAContribution):
                self._plans.append(self._cia_plan(contribution))
            elif isinstance(contribution, FlatMieContribution):
                self._plans.append(FlatMiePlan(self, self._pressure_levels))
            elif isinstance(contribution, LeeMieContribution):
                self._plans.append(
                    LeeMiePlan(
                        self,
                        self._p_centres_np,
                        physics.as_array(self.wngrid, dtype=self.dtype),
                    )
                )
            else:
                raise NotImplementedError(
                    "The differentiable model does not implement "
                    f"{type(contribution).__name__}; it supports Absorption, "
                    "Rayleigh, CIA, FlatMie and LeeMie."
                )

    def _absorption_plan(self) -> AbsorptionPlan:
        """Build the molecular absorption plan."""
        return AbsorptionPlan(
            [
                (gas, self._interpolators[gas])
                for gas in self.model.chemistry.activeGases
            ]
        )

    def _rayleigh_plan(self) -> RayleighPlan:
        """Build the Rayleigh scattering plan."""
        from taurex.util.scattering import rayleigh_sigma_from_name

        chemistry = self.model.chemistry
        terms = []
        for gas in list(chemistry.activeGases) + list(chemistry.inactiveGases):
            if gas not in self._mix_names:
                continue
            sigma = rayleigh_sigma_from_name(gas, self.wngrid)
            if sigma is None:
                continue
            terms.append((gas, physics.as_array(sigma, dtype=self.dtype)))
        return RayleighPlan(terms)

    def _cia_plan(self, contribution: CIAContribution) -> CiaPlan:
        """Build the collision induced absorption plan."""
        from taurex.cache import CIACache

        cache = CIACache()
        terms = []
        for pair_name in contribution.ciaPairs:
            cia = cache[pair_name]
            source = np.asarray(cia.wavenumberGrid, dtype=get_float_dtype())
            table = np.asarray(cia._xsec_grid, dtype=get_float_dtype())
            terms.append(
                (
                    cia.pairOne,
                    cia.pairTwo,
                    physics.as_array(
                        np.asarray(cia.temperatureGrid, dtype=get_float_dtype()),
                        dtype=self.dtype,
                    ),
                    # CIA.cia() applies np.interp, which clamps at the edges.
                    self._resample_table(table, source, hold=True),
                )
            )
        return CiaPlan(terms)

    # ------------------------------------------------------------------
    # Physics
    # ------------------------------------------------------------------
    def _temperature(self, values) -> Array:
        """Temperature at each layer centre in K."""
        from taurex.data.profiles.temperature import Isothermal
        from taurex.data.profiles.temperature import NPoint

        profile = self.model.temperature
        if isinstance(profile, Isothermal):
            return self._value(values, "T") * jnp.ones(self._n_layers, dtype=self.dtype)

        if isinstance(profile, NPoint):
            surface = self._node_pressure(
                values, "P_surface", profile.pressure_profile[0]
            )
            top = self._node_pressure(values, "P_top", profile.pressure_profile[-1])
            n_points = profile._p_points.shape[0]
            pressure_nodes = jnp.stack(
                [
                    surface,
                    *[self._value(values, f"P_point{i + 1}") for i in range(n_points)],
                    top,
                ]
            )
            temperature_nodes = jnp.stack(
                [
                    self._value(values, "T_surface"),
                    *[self._value(values, f"T_point{i + 1}") for i in range(n_points)],
                    self._value(values, "T_top"),
                ]
            )
            return physics.npoint_temperature(
                self._p_centres,
                pressure_nodes,
                temperature_nodes,
                profile._smooth_window,
            )

        raise NotImplementedError(
            "The differentiable model implements the Isothermal and NPoint "
            f"temperature profiles, got {type(profile).__name__}"
        )

    def _chemistry(self, values) -> t.Tuple[t.Dict[str, Array], Array]:
        """Mixing ratio profiles and mean molecular weight per layer.

        Parameters
        ----------
        values:
            Physical parameter values

        Returns
        -------
        mix, mu:
            Per-molecule mixing ratios and the mean molecular weight in kg

        """
        from taurex.data.profiles.chemistry import TaurexChemistry

        chemistry = self.model.chemistry
        if not isinstance(chemistry, TaurexChemistry):
            raise NotImplementedError(
                "The differentiable model implements TaurexChemistry, got "
                f"{type(chemistry).__name__}"
            )

        for gas in chemistry._gases:
            if type(gas).__name__ != "ConstantGas":
                raise NotImplementedError(
                    "The differentiable model implements ConstantGas mixing "
                    f"profiles, got {type(gas).__name__} for {gas.molecule}"
                )

        ones = jnp.ones(self._n_layers, dtype=self.dtype)

        mix: t.Dict[str, Array] = {}
        total = jnp.zeros(self._n_layers, dtype=self.dtype)
        for gas in chemistry._gases:
            profile = self._value(values, gas.molecule) * ones
            mix[gas.molecule] = profile
            total = total + profile

        remainder = 1.0 - total
        fill_gases = list(chemistry._fill_gases)
        if len(fill_gases) == 1:
            mix[fill_gases[0]] = remainder
        else:
            main = fill_gases[0]
            ratios = [self._value(values, f"{gas}_{main}") for gas in fill_gases[1:]]
            main_share = remainder / (1.0 + sum(ratios))
            mix[main] = main_share
            for gas, ratio in zip(fill_gases[1:], ratios, strict=True):
                mix[gas] = ratio * main_share

        mu = jnp.zeros(self._n_layers, dtype=self.dtype)
        for gas, profile in mix.items():
            mass = physics.as_array(chemistry.get_molecular_mass(gas), dtype=self.dtype)
            mu = mu + mass * profile

        return mix, mu

    def _planet(self, values) -> t.Tuple[Array, Array]:
        """Planet radius and mass in SI units."""
        planet = self.model.planet
        if self._has("planet_radius"):
            radius = self._value(values, "planet_radius") * self._r_jup
        else:
            radius = physics.as_array(
                planet.get_planet_radius(unit="m"), dtype=self.dtype
            )
        if self._has("planet_mass"):
            mass = self._value(values, "planet_mass") * self._m_jup
        else:
            mass = physics.as_array(planet.get_planet_mass(unit="kg"), dtype=self.dtype)
        return radius, mass

    def _has(self, name: str) -> bool:
        """Whether a fitting parameter exists on the model or observation."""
        return name in self._all_params

    def forward(self, theta: Array) -> t.Tuple[Array, Array, Array]:
        """Run the atmosphere and return everything needed downstream.

        Parameters
        ----------
        theta:
            Fitted parameters in prior space

        Returns
        -------
        depth:
            Native transit depth

        tau:
            Optical depth, shape ``(nlayers, nwn)``

        temperature:
            Temperature at each layer in K

        """
        values = self._parameters(theta)

        planet_radius, planet_mass = self._planet(values)
        temperature = self._temperature(values)
        mix, mu = self._chemistry(values)
        density = self._p_centres / (self._boltzmann() * temperature)

        altitude, _, _, deltaz = physics.altitude_gravity_scaleheight(
            planet_radius, planet_mass, temperature, mu, self._p_levels
        )
        path = physics.path_matrix(altitude[:-1], deltaz, planet_radius)

        thermal = ThermalState(
            temperature=temperature,
            pressure=self._p_centres,
            density=density,
            mix=mix,
            n_wavenumbers=self._n_wavenumbers,
        )

        weighted_sigma = jnp.zeros(
            (self._n_layers, self._n_wavenumbers), dtype=self.dtype
        )
        weight_cache: t.Dict[int, t.Optional[Array]] = {}
        for plan in self._plans:
            sigma = plan.sigma(values, thermal)
            if sigma is None:
                continue
            power = plan.density_power
            if power not in weight_cache:
                weight_cache[power] = (
                    None if power == 0 else density if power == 1 else density**power
                )
            weight = weight_cache[power]
            if weight is not None:
                sigma = sigma * weight[:, None]
            weighted_sigma = weighted_sigma + sigma

        tau = path @ weighted_sigma
        transmission = jnp.exp(-tau)

        # TransmissionModel.compute_absorption overwrites tau with exp(-tau)
        # and then integrates (1 - tau), so the darkening is 1 - transmission.
        integral = jnp.sum(
            (planet_radius + altitude[:-1])[:, None]
            * (1.0 - transmission)
            * deltaz[:, None]
            * 2.0,
            axis=0,
        )
        depth = (planet_radius**2 + integral) / self._star_radius**2
        return depth, tau, temperature

    def profile_state(self, theta: Array) -> t.Tuple[Array, Array, Array, Array]:
        """Per-layer quantities the profile uncertainties are built from.

        Returns the same arrays :class:`~taurex.model.SimpleForwardModel`
        accumulates in :meth:`compute_error` - the temperature profile, the
        active and inactive mixing ratio profiles and the native transit depth
        - but as one traceable call, so :func:`jax.vmap` can evaluate all the
        posterior draws at once instead of looping the numpy model.

        Parameters
        ----------
        theta:
            Fitted parameters in prior space

        Returns
        -------
        temperature, active, inactive, depth:
            Temperature per layer ``(nlayers,)``, active mixing ratios
            ``(nactive, nlayers)``, inactive mixing ratios
            ``(ninactive, nlayers)`` and the native transit depth
            ``(nwavenumbers,)``

        """
        values = self._parameters(theta)
        temperature = self._temperature(values)
        mix, _ = self._chemistry(values)
        depth, _, _ = self.forward(theta)
        active = jnp.stack([mix[name] for name in self._active_names])
        inactive = jnp.stack([mix[name] for name in self._inactive_names])
        return temperature, active, inactive, depth

    @staticmethod
    def _boltzmann() -> float:
        """Boltzmann constant in J/K."""
        from taurex.constants import KBOLTZ

        return KBOLTZ

    def native_spectrum(self, theta: Array) -> t.Tuple[np.ndarray, Array]:
        """Unbinned transmission spectrum.

        Parameters
        ----------
        theta:
            Fitted parameters in prior space

        Returns
        -------
        wngrid, depth:
            Wavenumber grid and transit depth

        """
        depth, _, _ = self.forward(theta)
        return self.wngrid, depth

    def spectrum(self, theta: Array) -> Array:
        """Binned model spectrum for a set of fitted parameters.

        Parameters
        ----------
        theta:
            Fitted parameters in prior space

        Returns
        -------
        :obj:`jax.Array`
            Model flux on the observation grid

        """
        depth, _, _ = self.forward(theta)
        if self._binning_matrix is None:
            return depth
        return self._binning_matrix @ depth

    def chi_squared(
        self,
        theta: Array,
        data: t.Optional[Array] = None,
        error: t.Optional[Array] = None,
    ) -> Array:
        """Chi-squared against the observation.

        ``data`` and ``error`` default to the observation the object was built
        with. Passing them lets the same compiled program be reused for a
        different dataset - a noise injection, or a jitter inflated error bar -
        without retracing, because the observation stops being a compile time
        constant.

        Parameters
        ----------
        theta:
            Fitted parameters in prior space

        data:
            Observed spectrum to fit; the built in observation when None

        error:
            1 sigma uncertainty per bin; the built in errors when None

        Returns
        -------
        :obj:`jax.Array`
            Scalar chi-squared

        """
        if data is None:
            data = self._data
        if error is None:
            error = self._error
        residual = (data - self.spectrum(theta)) / error
        return jnp.sum(residual * residual)

    def log_likelihood(
        self,
        theta: Array,
        data: t.Optional[Array] = None,
        error: t.Optional[Array] = None,
    ) -> Array:
        """Log likelihood, matching the convention of the taurex optimizers.

        Parameters
        ----------
        theta:
            Fitted parameters in prior space

        data:
            Observed spectrum to fit; the built in observation when None

        error:
            1 sigma uncertainty per bin; the built in errors when None. A
            traced error is what lets a jitter term be fitted, and it re-derives
            the normalisation from those errors rather than using the value
            cached at construction.

        Returns
        -------
        :obj:`jax.Array`
            Scalar log likelihood

        """
        if data is None and error is None:
            return -self._log_normalisation - 0.5 * self.chi_squared(theta)
        if data is None:
            data = self._data
        if error is None:
            error = self._error
        normalisation = jnp.sum(jnp.log(error)) + error.shape[0] * 0.5 * jnp.log(
            2.0 * jnp.pi
        )
        return -normalisation - 0.5 * self.chi_squared(theta, data=data, error=error)
