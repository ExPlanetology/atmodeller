# SPDX-FileCopyrightText: 2024-2026 Dan J. Bower <dbower@eaps.ethz.ch>
# SPDX-FileCopyrightText: 2024-2026 Paolo A. Sossi
#
# SPDX-License-Identifier: Apache-2.0

"""H2O solubility law of :cite:t:`D14` for a pure H2O fluid, validated against :cite:t:`Y23`"""

from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
import lineax as lx
import numpy as np
import optimistix as optx
from jaxtyping import Array, ArrayLike
from molmass import Formula

from atmodeller import override
from atmodeller.eos import ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE, THROW
from atmodeller.jax_utils import NpFloat, OptxSolver, Scalar, as_j64
from atmodeller.sci_utils import unit_conversion
from atmodeller.solubility.core import Solubility


class _H2O_duan14(Solubility):
    r"""H2O in silicate melts in equilibrium with a pure H2O fluid :cite:p:`D14`

    The model of :cite:t:`D14` for H2O-CO2 fluids, reduced to a pure H2O fluid
    (:cite:t:`D14{Equations 18, 20 and 21}`), with the fugacity of H2O, :math:`f`, from the gas
    equation of state chosen in Atmodeller:

    .. math::

        \ln \frac{f}{x} = \frac{c_1 + c_2 T + c_3 P^2}{R_k T}
        + \frac{(1 - x)^2}{R T} \left( \sum_j x_j w_j - \sum_{j < k} x_j x_k w_{jk} \right)

    where :math:`x` is the mole fraction of H2O in the melt on a single-oxygen basis
    (:cite:t:`D14{Equation 11}`), :math:`x_j` are the anhydrous mole fractions of the oxides,
    :math:`w_j` are the H2O-oxide interaction parameters of :cite:t:`D14{Table 4}`,
    :math:`w_{jk}` are the oxide-oxide interaction parameters of :cite:t:`GCR83{Table A4-3}`,
    :math:`T` is the temperature in K, and :math:`f` and :math:`P` are in kbar. :cite:t:`D14`
    does not give :math:`R`, :math:`R_k` or the calorie. As in the program of :cite:t:`D14`, they
    are 8.3 :math:`\mathrm{J\,K^{-1}\,mol^{-1}}`, 0.083
    :math:`\mathrm{kbar\,cm^3\,K^{-1}\,mol^{-1}}` and 4.2 J :cite:p:`Y23`. Using 8.314, 0.08314
    and 4.184 instead changes the solubility by up to 3%.

    The implementation is validated against the C program of :cite:t:`Y23`, which reproduces the
    program of :cite:t:`D14` to within 2.5%. For four melts from basalt to rhyolite at 0.1-20 kbar
    and 1173-1573 K, given the same H2O fugacity, this implementation agrees with it to within
    0.03%, and the difference comes only from the molar masses. No typos were found in the H2O
    parameters of :cite:t:`D14{Table 4}`, which agree with :cite:t:`Y23{Table 2}`. The model of
    :cite:t:`D14` was fitted with fugacities from the equation of state of :cite:t:`DZ06`, which
    its program uses with the low-pressure parameters at all pressures :cite:p:`Y23`. A different
    equation of state changes the solubility by about as much as it changes the fugacity: for
    example, at these conditions the fugacity of :cite:t:`ZD09` (``H2O_zhang09``) differs from
    that of the program by 1-2% below 2 kbar and by up to 6% at 4-20 kbar.

    The model is calibrated at 933-1693 K and up to 20 kbar (mostly at or below 8 kbar) to 7% on
    average. It has no hydroxyl species, so it is less accurate at low pressure: the average
    deviation is 14% below 0.25 kbar :cite:p:`D14`, and for basalt it underestimates the pure-H2O
    experiments of :cite:t:`DSH95` at 0.2-0.7 kbar and 1473 K by 20-55%. These experiments were
    not used in the calibration. At high pressure, the implied partial molar volume of H2O in the
    melt, :math:`2 c_3 P`, exceeds the molar volume of the H2O fluid above about 15 kbar. As a
    result, the solubility has a spurious maximum near 15-17 kbar and then decreases (to almost
    zero by 50 kbar at 1400 K). Do not use the model above about 15 kbar: beyond the maximum, the
    mass balance of an atmosphere above a magma ocean can have more than one solution.

    Args:
        sio2: SiO2 (wt%). Defaults to 50.8.
        tio2: TiO2 (wt%). Defaults to 1.84.
        al2o3: Al2O3 (wt%). Defaults to 13.7.
        fe2o3: Fe2O3 (wt%). Defaults to 0.
        feo: FeO (wt%). Defaults to 12.4.
        mno: MnO (wt%). Defaults to 0.22.
        mgo: MgO (wt%). Defaults to 6.67.
        cao: CaO (wt%). Defaults to 11.5.
        na2o: Na2O (wt%). Defaults to 2.68.
        k2o: K2O (wt%). Defaults to 0.15.

    The composition is normalised over these oxides. The defaults are for the MORB TT152-21-35 of
    :cite:t:`DSH95` (as in :cite:t:`MVC98{Table 1}`), with total iron as FeO.
    """

    oxides: ClassVar[tuple[str, ...]] = (
        "SiO2",
        "TiO2",
        "Al2O3",
        "Fe2O3",
        "FeO",
        "MnO",
        "MgO",
        "CaO",
        "Na2O",
        "K2O",
    )
    """Oxide components of the melt, in the order of :cite:t:`D14{Table 4}`"""
    oxygen_per_oxide: ClassVar[tuple[int, ...]] = (2, 2, 3, 3, 1, 1, 1, 1, 1, 1)
    """Number of oxygen atoms per formula unit of each oxide"""
    w_h2o_oxide: ClassVar[tuple[float, ...]] = (
        -41274.0,
        0.0,
        -347360.0,
        -11701.0,
        -65722.0,
        0.0,
        -131718.0,
        -202184.0,
        -266067.0,
        -308212.0,
    )
    """H2O-oxide interaction parameters (J/mol) of :cite:t:`D14{Table 4}`"""
    w_oxide_oxide_cal: ClassVar[tuple[tuple[float, ...], ...]] = (
        (),
        (-29364.5,),
        (-78563.2, -67349.7),
        (2637.93, -6821.82, 1240.32),
        (-9630.14, -4594.59, -59528.6, 4524.46),
        (5525.36, -2043.20, -1917.75, 212.196, -703.34),
        (-30353.6, 12673.6, -48674.8, -1277.03, -57925.8, -2810.1),
        (-64068.1, -102442.0, -98428.3, 1519.81, -59355.5, 699.123, -78924.5),
        (-73758.3, -101074.0, -135615.0, -3717.38, -36966.2, 780.15, -92611.4, -62779.9),
        (-87596.4, -40700.7, -175326.0, 283.726, -84579.5, -60.7241, -45162.9, -27908.0, -18129.7),
    )
    """Oxide-oxide interaction parameters (cal/mol) of :cite:t:`GCR83{Table A4-3}`, as listed by
    :cite:t:`Y23{Table 3}`: row ``i`` holds the parameters of oxide ``i`` with the oxides before
    it"""
    standard_state_coefficients: ClassVar[tuple[float, float, float]] = (162.95, 0.34, 0.61)
    """Coefficients :math:`c_1`, :math:`c_2` and :math:`c_3` of :cite:t:`D14{Table 4}`
    (:math:`c_4` to :math:`c_7` are zero for H2O)"""
    # These rounded constants are part of the model: the coefficients of D14 were fitted with
    # them and they reproduce the program of D14 (Y23). Do not replace them with the package
    # constants (atmodeller.sci_utils.GAS_CONSTANT and 4.184 J/cal), which change the solubility
    # by up to 3%.
    cal_to_j: ClassVar[float] = 4.2
    """Conversion from cal to J"""
    gas_constant_j: ClassVar[float] = 8.3
    """Gas constant :math:`R` (J/K/mol)"""
    gas_constant_kbar: ClassVar[float] = 0.083
    """Gas constant :math:`R_k` (kbar cm^3/K/mol)"""

    interaction: float = eqx.field(converter=float)
    r"""Interaction term :math:`\sum_j x_j w_j - \sum_{j < k} x_j x_k w_{jk}` (J/mol)"""
    oxygen_molar_mass: float = eqx.field(converter=float)
    """Mass of the anhydrous melt per mole of oxygen (g/mol)"""

    def __init__(
        self,
        sio2: Scalar = 50.8,
        tio2: Scalar = 1.84,
        al2o3: Scalar = 13.7,
        fe2o3: Scalar = 0.0,
        feo: Scalar = 12.4,
        mno: Scalar = 0.22,
        mgo: Scalar = 6.67,
        cao: Scalar = 11.5,
        na2o: Scalar = 2.68,
        k2o: Scalar = 0.15,
    ):
        wt_percent: NpFloat = np.array(
            [sio2, tio2, al2o3, fe2o3, feo, mno, mgo, cao, na2o, k2o], dtype=float
        )
        moles: NpFloat = wt_percent / np.array([Formula(oxide).mass for oxide in self.oxides])
        x: NpFloat = moles / moles.sum()

        # Symmetric matrix of the oxide-oxide interaction parameters (J/mol) with a zero diagonal
        w: NpFloat = np.zeros((len(self.oxides), len(self.oxides)))
        for i, row in enumerate(self.w_oxide_oxide_cal):
            for j, value in enumerate(row):
                w[i, j] = w[j, i] = value * self.cal_to_j

        # Half of the full quadratic form is the sum over j < k
        self.interaction = float(x @ np.array(self.w_h2o_oxide) - 0.5 * x @ w @ x)
        self.oxygen_molar_mass = float(
            wt_percent.sum() / (moles @ np.array(self.oxygen_per_oxide))
        )

    @staticmethod
    def _residual(scaled_x: Array, args: tuple[Array, Array]) -> Array:
        """Residual of the H2O equilibrium in terms of the mole fraction over its lower bound

        Args:
            scaled_x: Mole fraction of H2O in the melt divided by its lower bound
            args: Scaled interaction parameter and the lower bound of the mole fraction

        Returns:
            Residual
        """
        a, lower_bound = args

        return jnp.log(scaled_x) + a * jnp.square(1.0 - lower_bound * scaled_x)

    def mole_fraction(
        self, fugacity: ArrayLike, temperature: ArrayLike, pressure: ArrayLike
    ) -> Array:
        """Mole fraction of H2O in the melt on a single-oxygen basis

        Args:
            fugacity: Fugacity of H2O (bar)
            temperature: Temperature (K)
            pressure: Pressure (bar)

        Returns:
            Mole fraction of H2O on a single-oxygen basis
        """
        fugacity = as_j64(fugacity)
        temperature = as_j64(temperature)
        # Pressure and fugacity in kbar
        pressure_kbar: Array = as_j64(pressure) * 1.0e-3
        fugacity_kbar: Array = fugacity * 1.0e-3

        c1, c2, c3 = self.standard_state_coefficients
        standard_state: Array = c1 + c2 * temperature + c3 * jnp.square(pressure_kbar)
        target: Array = jnp.log(fugacity_kbar) - standard_state / (
            self.gas_constant_kbar * temperature
        )
        a: Array = self.interaction / (self.gas_constant_j * temperature)
        target, a = jnp.broadcast_arrays(target, a)

        # With a < 0, ln x = target - a (1 - x)^2 >= target, so x0 = exp(target) is a lower bound
        # of the root (and x0 exp(-a) an upper bound). The residual in y = x / x0 is increasing
        # and concave for x < 1 and is not positive at y = 1, so Newton's method started at y = 1
        # converges monotonically from below without overshooting the root.
        lower_bound: Array = jnp.exp(target)
        # The conditions are independent, so the Jacobian is tagged as diagonal: the linear solves
        # of the Newton steps and of the implicit adjoint are then elementwise
        solver: OptxSolver = optx.Newton(rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE)
        sol = optx.root_find(
            self._residual,
            solver,
            jnp.ones_like(target),
            args=(a, lower_bound),
            throw=THROW,
            tags=frozenset({lx.diagonal_tag}),
        )

        return lower_bound * sol.value

    @override
    def concentration(
        self, fugacity: ArrayLike, *, temperature: ArrayLike, pressure: ArrayLike, **kwargs
    ) -> Array:
        del kwargs
        x: Array = self.mole_fraction(fugacity, temperature, pressure)

        # Single-oxygen-basis mole fraction to mass fraction (inverse of Equation 11)
        ratio: Array = Formula("H2O").mass * x / ((1.0 - x) * self.oxygen_molar_mass)
        mass_fraction: Array = ratio / (1.0 + ratio)
        ppmw: Array = mass_fraction * unit_conversion.fraction_to_ppm

        return ppmw
