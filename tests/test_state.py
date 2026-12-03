# SPDX-FileCopyrightText: 2024-2026 Dan J. Bower <dbower@eaps.ethz.ch>
# SPDX-FileCopyrightText: 2024-2026 Paolo A. Sossi
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for atmodeller.state"""

import logging

import numpy as np
import pytest

from atmodeller import EquilibriumModel, Planet, console_logger
from atmodeller.containers import ChemicalSpecies, ReservoirSpecies
from atmodeller.engine import is_valid_model
from atmodeller.phases import PurePhase
from atmodeller.solubility import get_solubility_models
from atmodeller.state import BasePlanet, PressureScalingLawPlanet, ThermodynamicState

logger: logging.Logger = console_logger()
logger.setLevel(logging.WARNING)

H2O_g: ChemicalSpecies = ChemicalSpecies.create_gas("H2O")


def test_thermodynamic_state_update() -> None:
    """Tests ThermodynamicState.update with temperature and pressure kwargs."""
    state: ThermodynamicState = ThermodynamicState.from_species(
        (H2O_g,), pressure=2.0, temperature=1000.0
    )

    updated_state: ThermodynamicState = state.update(temperature=1500.0, pressure=5.0)

    assert float(updated_state.temperature) == pytest.approx(1500.0)
    assert float(updated_state.pressure) == pytest.approx(5.0)
    # Original state is unaffected (immutability)
    assert float(state.temperature) == pytest.approx(1000.0)
    assert float(state.pressure) == pytest.approx(2.0)

    # The background masses are kept consistent: melt + solid = mass, split by the melt fraction
    melt, solid, metal = (
        state.silicate_melt_phase_index,
        state.silicate_solid_phase_index,
        state.metal_phase_index,
    )
    updated_state = state.update(mass=4.0, melt_fraction=0.25, background_metal_mass=2.0)
    phases = updated_state.phase_system.phases
    assert float(phases[melt].background_mass) == pytest.approx(1.0)
    assert float(phases[solid].background_mass) == pytest.approx(3.0)
    assert float(phases[metal].background_mass) == pytest.approx(2.0)
    # A fraction that is not given keeps its current value
    phases = updated_state.update(mass=8.0).phase_system.phases
    assert float(phases[melt].background_mass) == pytest.approx(2.0)
    assert float(phases[solid].background_mass) == pytest.approx(6.0)
    # The silicate molar mass applies to the melt and the solid
    phases = state.update(
        background_silicate_molar_mass=0.1, background_metal_molar_mass=0.05
    ).phase_system.phases
    assert float(phases[melt].background_molar_mass) == pytest.approx(0.1)
    assert float(phases[solid].background_molar_mass) == pytest.approx(0.1)
    assert float(phases[metal].background_molar_mass) == pytest.approx(0.05)


def _background_masses(planet: BasePlanet) -> tuple[float, float, float]:
    """Background core, melt and solid masses (kg)"""
    phases = planet.phase_system.phases
    return (
        float(planet.background_metallic_core_mass),
        float(phases[planet.silicate_melt_phase_index].background_mass),
        float(phases[planet.silicate_solid_phase_index].background_mass),
    )


def test_base_planet_update() -> None:
    """BasePlanet.update keeps the planet mass and the background core, melt and solid masses
    consistent, whichever of planet_mass, core_mass_fraction and mantle_melt_fraction changes."""
    planet: BasePlanet = PressureScalingLawPlanet.from_species(
        (H2O_g,), temperature=1000.0, core_mass_fraction=0.3, mantle_melt_fraction=0.4
    )
    mass: float = float(planet.background_planet_mass)

    def check(updated: BasePlanet, planet_mass: float, core_fraction: float, melt: float) -> None:
        core, melt_mass, solid = _background_masses(updated)
        assert float(updated.background_planet_mass) == pytest.approx(planet_mass)
        assert core + melt_mass + solid == pytest.approx(planet_mass)
        assert core == pytest.approx(planet_mass * core_fraction)
        assert melt_mass / (melt_mass + solid) == pytest.approx(melt)

    # Only the planet mass: the core and mantle are rescaled, keeping both fractions
    check(planet.update(planet_mass=2 * mass), 2 * mass, 0.3, 0.4)
    # Only the core fraction: the mantle takes the rest, keeping its melt fraction
    check(planet.update(core_mass_fraction=0.5), mass, 0.5, 0.4)
    # Only the melt fraction
    check(planet.update(mantle_melt_fraction=0.9), mass, 0.3, 0.9)
    # All together
    check(planet.update(planet_mass=6.0e24, core_mass_fraction=0.2), 6.0e24, 0.2, 0.4)
    # The molar masses change without changing the masses
    updated: BasePlanet = planet.update(background_silicate_molar_mass=0.1)
    check(updated, mass, 0.3, 0.4)
    assert float(
        updated.phase_system.phases[planet.silicate_solid_phase_index].background_molar_mass
    ) == pytest.approx(0.1)


def test_dissolved_species_raise() -> None:
    """A dissolved species raises without its gas species, outside the silicate melt, or when a
    model has no melt to dissolve in, unless the melt has a liquid end-member included in its
    mass"""
    H2O_d: ReservoirSpecies = ReservoirSpecies.create_dissolved(
        "H2O", solubility=get_solubility_models()["H2O_basalt_dixon95"]
    )
    H2_g: ChemicalSpecies = ChemicalSpecies.create_gas("H2")

    with pytest.raises(ValueError, match="H2O_d needs the gas species H2O_g"):
        BasePlanet.from_species((H2_g,), silicate_melt_species=(H2O_d,))
    with pytest.raises(
        ValueError, match=r"metal phase cannot have dissolved species.*H2O_d \(dissolved\)"
    ):
        BasePlanet.from_species((H2O_g,), metal_species=(H2O_d,))

    # The second model has no melt, which is checked before solving
    planet: Planet = Planet.from_species(
        (H2O_g, H2_g), silicate_melt_species=(H2O_d,), mantle_melt_fraction=np.array([1.0, 0.0])
    )
    model: EquilibriumModel = EquilibriumModel.from_state(
        planet,
        mass_constraints={"H": 1.0e20, "O": 1.0e21},
    )
    with pytest.raises(ValueError, match=r"Models \[1\] have species dissolved .* but no melt"):
        model.solve_with_default()

    # Inside JIT, where this is not checked, such a model is not well posed (invalid_model)
    valid_by_model: list[bool] = [
        bool(is_valid_model(model.update_state(mantle_melt_fraction=f).parameters))
        for f in (1.0, 0.0)
    ]
    assert valid_by_model == [True, False]

    # A melt with a species that is not dissolved and is included in its mass can have no
    # background mass, e.g. a melt that can evaporate completely, since its mass is solved for
    SiO2_l: ChemicalSpecies = ChemicalSpecies.from_end_member(
        "liquid", formula="SiO2", include_in_phase_mass=True
    )
    evaporable: Planet = Planet.from_species(
        tuple(ChemicalSpecies.create_gas(name) for name in ("SiO", "O2")),
        silicate_melt_species=(SiO2_l,),
        mantle_melt_fraction=0.0,
    )
    evaporable_model: EquilibriumModel = EquilibriumModel.from_state(
        evaporable, mass_constraints={"Si": 1.0e18, "O": 1.1e18}
    )
    evaporable_model._check_melt()
    assert bool(is_valid_model(evaporable_model.parameters))


def test_mass_constraint_not_positive_raises() -> None:
    """A mass constraint of zero or less raises before solving, since every species of the element
    would need exactly zero moles, and a tiny positive mass constraint is solved"""
    species: tuple[ChemicalSpecies, ...] = (
        H2O_g,
        ChemicalSpecies.create_gas("H2"),
        ChemicalSpecies.create_gas("O2"),
    )
    planet: Planet = Planet.from_species(species, temperature=1500)

    model: EquilibriumModel = EquilibriumModel.from_state(
        planet, mass_constraints={"H": 1.0e20, "O": np.array([1.0e21, 0.0])}
    )
    with pytest.raises(
        ValueError, match=r"Models \[1\] have a mass constraint of zero .* \['O'\]"
    ):
        model.solve_with_default()

    # Inside JIT, where this is not checked, such a model is not well posed (invalid_model)
    valid_by_model: list[bool] = [
        bool(
            is_valid_model(
                EquilibriumModel.from_state(
                    planet, mass_constraints={"H": 1.0e20, "O": o}
                ).parameters
            )
        )
        for o in (1.0e21, 0.0, -1.0)
    ]
    assert valid_by_model == [True, False, False]

    model = EquilibriumModel.from_state(planet, mass_constraints={"H": 1.0e20, "O": 1.0e-20})
    assert bool(np.all(model.solve_with_default().checked_solution.success))


def test_duplicate_names_raise() -> None:
    """Two species, or two phases, with the same name raise"""
    with pytest.raises(ValueError, match="Species names must be unique"):
        BasePlanet.from_species((H2O_g, H2O_g))
    with pytest.raises(ValueError, match="Phase names must be unique"):
        graphite: PurePhase = PurePhase.from_end_member("graphite")
        BasePlanet.from_species((H2O_g,), condensates=(graphite, graphite))


def test_misplaced_species_raise() -> None:
    """A gas outside the gas phase, or a condensed species in it, raises"""
    C_graphite: ChemicalSpecies = ChemicalSpecies.from_end_member("graphite")

    with pytest.raises(ValueError, match=r"gas species.*C_graphite \(condensed\)"):
        BasePlanet.from_species((H2O_g, C_graphite))
    with pytest.raises(ValueError, match=r"silicate_melt phase.*H2O_g \(gas\)"):
        BasePlanet.from_species((H2O_g,), silicate_melt_species=(H2O_g,))
    with pytest.raises(ValueError, match="A pure phase has a condensed species"):
        PurePhase(H2O_g)
