# SPDX-FileCopyrightText: 2024-2026 Dan J. Bower <dbower@eaps.ethz.ch>
# SPDX-FileCopyrightText: 2024-2026 Paolo A. Sossi
#
# SPDX-License-Identifier: Apache-2.0

"""Equilibrium model API

Provides :class:`EquilibriumModel`, the user-facing entry point for running thermodynamic
equilibrium calculations from a prepared :class:`~atmodeller.parameters.Parameters` object.

The module couples immutable model parameters to a compiled solver callable, then exposes small
wrapper methods for solving and parameter updates while preserving Equinox tree semantics.

Typical usage:

.. code-block:: python

    from atmodeller.classes import EquilibriumModel
    from atmodeller.parameters import Parameters

    # Create Parameters object (not shown)
    parameters = Parameters(...)
    model = EquilibriumModel(parameters)
    output = model.solve_with_default()
"""

import logging
from collections.abc import Callable, Mapping
from typing import Any, Literal, Self, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike, Float, PRNGKeyArray

from atmodeller.constants import SILICATE_MELT_PHASE_INDEX
from atmodeller.containers import SolverParameters, SpeciesCollection, get_formula_matrix
from atmodeller.initializer import ElementPotentialInitializer, InitializerProtocol
from atmodeller.interfaces import ActivityConstraintProtocol
from atmodeller.jax_utils import as_j64
from atmodeller.output import Output
from atmodeller.parameters import Parameters
from atmodeller.solvers import make_solver
from atmodeller.state import BaseThermodynamicState

logger: logging.Logger = logging.getLogger(__name__)

SolverCallable = Callable[
    [Parameters, PRNGKeyArray, Float[Array, "n_batch twice_species"]], Output
]


class EquilibriumModel(eqx.Module):
    """Main user-facing API to run equilibrium calculations

    The model bundles immutable :class:`~atmodeller.parameters.Parameters`, an initializer for
    the solver's initial guess, a compiled solver closure, and a random key used by stochastic
    solver routines.

    Args:
        parameters: Fully prepared model parameters, including state, constraints, and solver
            settings.
        initializer: Initializer for the cold initial guess, used for batch elements without an
            initial guess. Defaults to
            :class:`~atmodeller.initializer.element_potential.ElementPotentialInitializer`.
    """

    parameters: Parameters
    initializer: InitializerProtocol
    solver: SolverCallable
    key: PRNGKeyArray

    def __init__(self, parameters: Parameters, *, initializer: InitializerProtocol | None = None):
        self.parameters = parameters
        self.initializer = ElementPotentialInitializer() if initializer is None else initializer
        self.solver = make_solver(parameters, self.initializer)
        self.key = jax.random.PRNGKey(0)

    @classmethod
    def from_state(
        cls,
        state: BaseThermodynamicState,
        *,
        activity_constraints: Mapping[str, ActivityConstraintProtocol] | None = None,
        mass_constraints: Mapping[str, ArrayLike] | None = None,
        mass_units: Literal["mass", "moles"] = "mass",
        solver_parameters: SolverParameters | None = None,
        initializer: InitializerProtocol | None = None,
    ) -> Self:
        """Builds a model by constructing :class:`~atmodeller.parameters.Parameters` internally.

        This is a convenience constructor equivalent to creating ``Parameters(...)`` first and
        then passing that object to :class:`EquilibriumModel`.

        Args:
            state: Thermodynamic state
            activity_constraints: Optional activity/fugacity constraint mapping. Defaults to
                ``None``.
            mass_constraints: Optional mapping of an element, or a formula of elements in the
                system, to its mass constraint (see :class:`~atmodeller.parameters.Parameters`).
                Defaults to ``None``.
            mass_units: Units used for ``mass_constraints``. Defaults to ``"mass"``.
            solver_parameters: Optional solver parameter object. Defaults to ``None``.
            initializer: Optional initializer for the cold initial guess. Defaults to ``None``.

        Returns:
            A new :class:`EquilibriumModel` instance
        """
        parameters: Parameters = Parameters(
            state=state,
            activity_constraints=activity_constraints,
            mass_constraints=mass_constraints,
            mass_units=mass_units,
            solver_parameters=solver_parameters,
        )

        return cls(parameters, initializer=initializer)

    def solve(self, initial_guess: Float[Array, "n_batch twice_species"]) -> Output:
        """Runs the solver and returns the output state.

        Note:
            This method is intentionally a thin Python wrapper. The heavy numerical path is
            compiled inside ``self.solver``
            (created by :func:`~atmodeller.solvers.make_solver`).
            The same key is reused for repeat calls, so stochastic branches remain deterministic.

        Args:
            initial_guess: Initial guess for the solver, typically a broadcasted array of
                log number moles and log stabilities. Rows are used as given, and rows that
                contain ``NaN`` are replaced by the cold guess of the model's initializer.

        Returns:
            An :class:`~atmodeller.output.Output` instance

        Raises:
            ValueError: If any model of the batch is not well posed: its constraints do not match
                its components, an element of a condensate imposed stable has a mass constraint,
                species are dissolved in a melt of zero mass, or a mass constraint is zero or
                less. The whole batch is rejected before solving. Inside a JIT-compiled function
                of your own, where the constraints are traced, this is not checked, and such a
                model is instead not solved and not retried, with the result ``invalid_model``.
        """
        self._check_constraints()
        self._check_melt()
        self._check_mass()
        # A strongly typed float64 array, so that the compiled solver is reused whatever the
        # source of the guess: a weakly typed guess (e.g. jnp.full with a Python float) would
        # otherwise compile the solver again
        initial_guess = as_j64(initial_guess)
        self._log_initial_guess(initial_guess)

        return self.solver(self.parameters, self.key, initial_guess)

    def _check_constraints(self) -> None:
        """Checks that the constraints of each model match the components of the species

        The activity and mass constraints together must number the components of the species,
        which is the rank of the formula matrix, less the condensates that are imposed stable,
        since the activity of each of these is fixed, and the mass constraints must be
        independent. The number of components is fewer than the number of elements when elements
        occur in fixed ratios in every species, e.g. H and O when the only species are ``H2O_g``
        and ``H2O_l``. The elements of a condensate imposed stable cannot have a mass constraint,
        since its amount is not solved for. Nothing is checked if the constraints are traced
        (inside JIT), when such a model fails instead.

        Raises:
            ValueError: If the constraints of a model do not match the components
        """
        try:
            activity_active: np.ndarray = np.asarray(
                self.parameters.activity_constraints.active(), dtype=bool
            )
            mass_active: np.ndarray = np.asarray(
                self.parameters.mass_constraints.active(), dtype=bool
            )
        except jax.errors.TracerArrayConversionError:
            return

        batch_size: int = self.parameters.batch_size
        activity_active = np.broadcast_to(activity_active, (batch_size, activity_active.shape[-1]))
        mass_active = np.broadcast_to(mass_active, (batch_size, mass_active.shape[-1]))

        species: SpeciesCollection = self.parameters.mass_constraints.species
        species_names: tuple[str, ...] = self.parameters.activity_constraints.species.species_names
        elements: tuple[str, ...] = species.unique_elements
        formula_matrix: np.ndarray = get_formula_matrix(species)
        number_components: int = species.number_components
        # A condensate that is imposed stable has no unknowns, and its fixed activity constrains
        # the system like an activity constraint
        imposed: list[str] = [
            species_.name for species_ in species.reaction_species if species_.number_solution == 0
        ]
        number_needed: int = number_components - len(imposed)
        imposed_elements: np.ndarray = species.imposed_stable_elements

        # Models with the same active constraints are checked once
        patterns, first_model = np.unique(
            np.concatenate((activity_active, mass_active), axis=-1), axis=0, return_index=True
        )
        for pattern, model in zip(patterns, first_model):
            activity_row, mass_row = pattern[: len(species_names)], pattern[len(species_names) :]
            mass_on_imposed: list[str] = [
                element
                for element, active, in_imposed in zip(elements, mass_row, imposed_elements)
                if active and in_imposed
            ]
            if mass_on_imposed:
                raise ValueError(
                    f"Model {model} has mass constraints on {mass_on_imposed}, which are elements "
                    f"of the condensates imposed stable {imposed}. The amount of a condensate "
                    "imposed stable is not solved for, so its elements cannot have a mass "
                    "constraint. Either remove these mass constraints, so that the condensate is "
                    "an unlimited reservoir of its elements, or solve for its stability "
                    "(solve_for_stability=True), which solves for its amount and whether it is "
                    "present."
                )
            constrained: list[str] = [
                name for name, active in zip(species_names, activity_row) if active
            ] + [element for element, active in zip(elements, mass_row) if active]
            if len(constrained) != number_needed:
                imposed_note: str = (
                    f", less the {len(imposed)} condensates imposed stable {imposed}"
                    if imposed
                    else ""
                )
                raise ValueError(
                    f"Model {model} has {len(constrained)} constraints {constrained}, but "
                    f"{number_needed} are needed: the {number_components} components of the "
                    f"species{imposed_note}. The number of components is the number of elements "
                    f"{elements} unless elements occur in fixed ratios in every species, which "
                    "then need only one constraint between them."
                )
            mass_elements: list[str] = [e for e, active in zip(elements, mass_row) if active]
            if np.linalg.matrix_rank(formula_matrix[mass_row]) != len(mass_elements):
                raise ValueError(
                    f"Model {model} has mass constraints on {mass_elements} that are not "
                    "independent, since some of these elements occur in fixed ratios in every "
                    "species. Constrain only one element of each fixed ratio."
                )

    def _check_melt(self) -> None:
        """Checks that each model with species dissolved in the silicate melt has melt

        A melt of zero mass, e.g. with ``mantle_melt_fraction=0``, cannot dissolve anything: the
        dissolved amounts would have to be exactly zero, which the solver cannot reach, so such a
        model cannot be solved. A tiny melt mass is not a substitute, since the solubility laws
        then put unphysical amounts into it. A melt with a species that is not dissolved and has
        ``include_in_phase_mass=True`` (e.g. a liquid end-member) is not checked, since its mass
        is solved for and it can have no background mass, e.g. a melt that can evaporate
        completely. Nothing is checked if the melt mass is traced (inside JIT), when such a model
        fails instead.

        Raises:
            ValueError: If a model has species dissolved in the silicate melt but no melt
        """
        phases: tuple = self.parameters.reaction_system.phase_system.phases
        if len(phases) <= SILICATE_MELT_PHASE_INDEX:
            return
        melt: Any = phases[SILICATE_MELT_PHASE_INDEX]
        if melt.is_empty or melt.has_tracked_solvent:
            return

        try:
            melt_mass: np.ndarray = np.ravel(np.asarray(melt.background_mass, dtype=float))
        except jax.errors.TracerArrayConversionError:
            return

        no_melt: np.ndarray = np.flatnonzero(~(melt_mass > 0))
        if no_melt.size:
            models: str = (
                "Every model has"
                if melt_mass.size == 1
                else f"Models {no_melt[:10].tolist()} have"
            )
            raise ValueError(
                f"{models} species dissolved in the silicate melt {melt.species_names} but "
                "no melt (a melt mass of 0, e.g. mantle_melt_fraction=0). Nothing can dissolve "
                "without melt, and a tiny melt fraction is not a substitute, since the solubility "
                "laws then put unphysical amounts into the melt. For stages without melt, use a "
                "model without silicate_melt_species. A melt with a species that is not dissolved "
                "and has include_in_phase_mass=True (e.g. a liquid end-member) can have a melt "
                "mass of 0, since its mass is solved for."
            )

    def _check_mass(self) -> None:
        """Checks that every active mass constraint is positive

        A mass constraint of zero (or less) cannot be solved: the elemental mass residual is the
        ratio of the element's moles to its constraint, less one, which is unbounded at zero, and
        the moles of every species of the element would have to be exactly zero, which the solver
        (in log moles) cannot reach. A tiny positive constraint is solved. Nothing is checked if
        the constraints are traced (inside JIT), when such a model is not well posed instead
        (:func:`~atmodeller.engine.is_valid_model`).

        Raises:
            ValueError: If a model has a mass constraint of zero or less
        """
        try:
            abundance: np.ndarray = np.asarray(
                self.parameters.mass_constraints.abundance(), dtype=float
            )
        except jax.errors.TracerArrayConversionError:
            return

        abundance = np.reshape(abundance, (-1, abundance.shape[-1]))
        not_positive: np.ndarray = ~np.isnan(abundance) & ~(abundance > 0)
        if np.any(not_positive):
            elements: tuple[str, ...] = self.parameters.mass_constraints.species.unique_elements
            bad_elements: list[str] = [
                element for element, bad in zip(elements, np.any(not_positive, axis=0)) if bad
            ]
            bad_models: np.ndarray = np.flatnonzero(np.any(not_positive, axis=-1))
            models: str = (
                "Every model has"
                if abundance.shape[0] == 1
                else f"Models {bad_models[:10].tolist()} have"
            )
            raise ValueError(
                f"{models} a mass constraint of zero or less on {bad_elements}, which cannot be "
                "solved: every species of such an element would need exactly zero moles. To "
                "leave an element out, remove its species and its mass constraint; for a trace "
                "amount, use a small positive mass constraint."
            )

    def _log_initial_guess(self, initial_guess: ArrayLike) -> None:
        """Logs how many models start from the initializer's cold guess and how many from the
        given initial guess. Nothing is logged if the initial guess is traced (inside JIT).

        Args:
            initial_guess: Initial guess for the solver
        """
        try:
            guess: np.ndarray = np.atleast_2d(np.asarray(initial_guess))
        except jax.errors.TracerArrayConversionError:
            return

        batch_size: int = self.parameters.batch_size
        cold: np.ndarray = np.broadcast_to(np.any(np.isnan(guess), axis=-1), (batch_size,))
        logger.info(
            "Initial guess: %d model(s) from %s, %d model(s) from the given initial guess",
            np.count_nonzero(cold),
            type(self.initializer).__name__,
            batch_size - np.count_nonzero(cold),
        )

    def solve_with_default(self) -> Output:
        """Runs the solver with a default initial guess.

        Note:
            Like :meth:`solve`, this method is a lightweight non-jitted wrapper around the
            already-jitted ``self.solver`` callable.

        Returns:
            An :class:`~atmodeller.output.Output` instance

        Raises:
            ValueError: If any model of the batch is not well posed (see :meth:`solve`)
        """
        initial_guess: Float[Array, "n_batch twice_species"] = jnp.full(
            (
                self.parameters.batch_size,
                self.parameters.reaction_system.species.number_species * 2,
            ),
            jnp.nan,
            dtype=jnp.float64,
        )

        return self.solve(initial_guess)

    def rebuild_solver(self) -> Self:
        """Rebuilds the compiled solver from the model's current parameters.

        The update methods (:meth:`update_state` and :meth:`update_constraints`) keep the shapes
        of the parameters, and raise an error for a value of another shape, so a model updated
        with them never needs this. It is only needed after the parameters have been changed in
        another way that changes their shapes or batching, e.g. with :func:`equinox.tree_at`,
        since the solver is built for the shapes and batching of the parameters it was created
        with.

        Returns:
            A new instance of :class:`EquilibriumModel` with a rebuilt solver
        """
        solver_rebuilt: SolverCallable = make_solver(self.parameters, self.initializer)
        model_rebuilt: EquilibriumModel = eqx.tree_at(lambda m: m.solver, self, solver_rebuilt)

        return cast(Self, model_rebuilt)

    def update_constraints(
        self,
        *,
        activity_constraints: Mapping[str, ActivityConstraintProtocol] | None = None,
        mass_constraints: Mapping[str, ArrayLike] | None = None,
        mass_units: Literal["mass", "moles"] = "mass",
    ) -> Self:
        """Returns a model with updated mass and activity/fugacity constraints.

        This is a convenience wrapper around
        :meth:`atmodeller.parameters.Parameters.update_constraints` that preserves the immutable
        Equinox tree semantics of the model.

        An update keeps the structure of the model, so that a compiled solver can be reused:

        - Mass constraints are keyed by element (e.g. ``"H"``), not by species, and a constraint
          is switched off with ``NaN`` and on with a finite value.
        - An activity/fugacity constraint keeps its type: it can be given new values (e.g. a new
          ``log10_shift`` of a buffer, or ``NaN`` to switch it off), but not replaced by a
          constraint of another type, which raises an error. Build a new model for that.

        Args:
            activity_constraints: New activity/fugacity constraint mapping. Defaults to ``None``.
            mass_constraints: New mass-constraint mapping. Defaults to ``None``.
            mass_units: Units of ``mass_constraints``, ``"mass"`` (kg) or ``"moles"``, for this
                call only: they are not inherited from the units with which the model was created.
                Defaults to ``"mass"``.

        Returns:
            A new model instance with updated parameters

        Raises:
            ValueError: If a key is not in the system, or a constraint changes type
        """
        parameters_updated: Parameters = self.parameters.update_constraints(
            activity_constraints=activity_constraints,
            mass_constraints=mass_constraints,
            mass_units=mass_units,
        )
        model_updated: EquilibriumModel = eqx.tree_at(
            lambda m: m.parameters, self, parameters_updated
        )

        return cast(Self, model_updated)

    def update_state(self, **kwargs: object) -> Self:
        """Returns a model with an updated thermodynamic state.

        Keyword arguments are forwarded to ``self.parameters.update_state``, which in turn forwards
        them to the underlying thermodynamic state's ``update`` implementation. For example,
        ``model.update_state(temperature=1500)``.

        Args:
            **kwargs: Keyword arguments accepted by the state ``update`` method

        Returns:
            A new model instance with updated parameters
        """
        parameters_updated: Parameters = self.parameters.update_state(**kwargs)
        model_updated: EquilibriumModel = eqx.tree_at(
            lambda m: m.parameters, self, parameters_updated
        )

        return cast(Self, model_updated)
