# SPDX-FileCopyrightText: 2024-2026 Dan J. Bower <dbower@eaps.ethz.ch>
# SPDX-FileCopyrightText: 2024-2026 Paolo A. Sossi
#
# SPDX-License-Identifier: Apache-2.0

"""Tests solubility laws for hydrogen species"""

import inspect
import logging
from typing import cast

import numpy as np
from jaxtyping import ArrayLike

from atmodeller import console_logger
from atmodeller.interfaces import RedoxBufferProtocol
from atmodeller.solubility import get_solubility_models
from atmodeller.solubility._duan import _H2O_duan14
from atmodeller.solubility._hydrogen_species import _H2_chachan18
from atmodeller.solubility.core import Solubility
from atmodeller.thermodata import IronWustiteBuffer

logger: logging.Logger = console_logger()
logger.setLevel(logging.WARNING)

# RTOL: float = 1.0e-8
RTOL: float = 0.05
"""Relative tolerance"""
# ATOL: float = 1.0e-8
ATOL: float = 0.05
"""Absolute tolerance"""

LOG10_SHIFT: ArrayLike = 0
IW: RedoxBufferProtocol = IronWustiteBuffer(LOG10_SHIFT)

# Test a non-unity fugacity so the exponent is relevant for a power law solubility.
TEST_FUGACITY: ArrayLike = 2  # bar
TEST_TEMPERATURE: ArrayLike = 2000  # K
TEST_PRESSURE: ArrayLike = 10  # bar
TEST_FO2: ArrayLike = np.exp(IW.log_fugacity(TEST_TEMPERATURE, TEST_PRESSURE))

logger.info("TEST_FUGACITY = %e bar", TEST_FUGACITY)
logger.info("TEST_TEMPERATURE = %e K", TEST_TEMPERATURE)
logger.info("TEST_PRESSURE = %e bar", TEST_PRESSURE)
logger.info("TEST_FO2 = %e bar", TEST_FO2)

solubility_models: dict[str, Solubility] = get_solubility_models()


def test_H2_andesite_hirschmann(check_values) -> None:
    """Tests H2 in synthetic andesite :cite:p:`HWA12`.

    Reference Parameters (fH2, H2 Conc) from Table 2 Values for Andesite, Experiment 901
    """

    function_name: str = inspect.currentframe().f_code.co_name  # type: ignore
    solubility_model: Solubility = solubility_models["H2_andesite_hirschmann12"]
    target_concentration: ArrayLike = 9000
    test_fugacity_H2_hirschmann_andesite: ArrayLike = 72269
    check_values.concentration(
        function_name,
        solubility_model,
        target_concentration,
        test_fugacity_H2_hirschmann_andesite,
        TEST_TEMPERATURE,
        TEST_PRESSURE,
        TEST_FO2,
        rtol=0.1,
        pinned=8554.983406904068,
    )


def test_H2_basalt_hirschmann(check_values) -> None:
    """Tests H2 in synthetic basalt :cite:p:`HWA12`.

    Reference Parameters (fH2, H2 Conc) from Table 2 Values for Basalt, Average of Experiments A697
    and A711.
    """

    function_name: str = inspect.currentframe().f_code.co_name  # type: ignore
    solubility_model: Solubility = solubility_models["H2_basalt_hirschmann12"]
    target_concentration: ArrayLike = 2200
    test_fugacity_H2_hirschmann_basalt: ArrayLike = 19058
    check_values.concentration(
        function_name,
        solubility_model,
        target_concentration,
        test_fugacity_H2_hirschmann_basalt,
        TEST_TEMPERATURE,
        TEST_PRESSURE,
        TEST_FO2,
        rtol=0.01,
        pinned=2208.9844882660764,
    )


def test_H2_silicic_melts_gaillard(check_values) -> None:
    """Tests Fe-H redox exchange in silicate glasses :cite:p:`GSM03`.

    Reference Parameters (fH2 and H2 Conc) from Table 4, No. 29
    """

    function_name: str = inspect.currentframe().f_code.co_name  # type: ignore
    solubility_model: Solubility = solubility_models["H2_silicic_melts_gaillard03"]
    target_concentration: ArrayLike = 2.1
    test_fugacity_H2_gaillard: ArrayLike = 8
    check_values.concentration(
        function_name,
        solubility_model,
        target_concentration,
        test_fugacity_H2_gaillard,
        TEST_TEMPERATURE,
        TEST_PRESSURE,
        TEST_FO2,
        rtol=0.1,
        pinned=2.2021975144012234,
    )


def test_H2O_ano_dio_newcombe(check_values) -> None:
    """Tests H2O in anorthite-diopside-eutectic compositions :cite:p:`NBB17`.

    Reference Parameters (fH2O and H2O Conc) from Table 2, Experiment AD26
    """

    function_name: str = inspect.currentframe().f_code.co_name  # type: ignore
    solubility_model: Solubility = solubility_models["H2O_ano_dio_newcombe17"]
    target_concentration: ArrayLike = 229
    test_fugacity_H2O_newcombe_andio: ArrayLike = 0.1
    check_values.concentration(
        function_name,
        solubility_model,
        target_concentration,
        test_fugacity_H2O_newcombe_andio,
        TEST_TEMPERATURE,
        TEST_PRESSURE,
        TEST_FO2,
        rtol=0.01,
        pinned=229.8975858942412,
    )


def test_H2O_basalt_dixon(check_values) -> None:
    """Tests H2O in MORB liquids :cite:p:`DSH95`.

    Reference Parameters (fH2O and H2O Conc) from Table 5, fH2O=25 bar
    """

    function_name: str = inspect.currentframe().f_code.co_name  # type: ignore
    solubility_model: Solubility = solubility_models["H2O_basalt_dixon95"]
    target_concentration: ArrayLike = 5200
    test_fugacity_H2O_dixon_basalt: ArrayLike = 25
    check_values.concentration(
        function_name,
        solubility_model,
        target_concentration,
        test_fugacity_H2O_dixon_basalt,
        TEST_TEMPERATURE,
        TEST_PRESSURE,
        TEST_FO2,
        rtol=0.1,
        pinned=4825.0,
    )


def test_H2O_basalt_dixon_table5(check_values) -> None:
    """Tests H2O in MORB liquids, fitted to the model of :cite:p:`DSH95`.

    Reference Parameters (fH2O and H2O Conc) from Table 5, P = 1000 bar, fH2O = 993 bar, total
    H2O = 3.22 wt%. The fit reproduces it within 1.3%.
    """

    function_name: str = inspect.currentframe().f_code.co_name  # type: ignore
    solubility_model: Solubility = solubility_models["H2O_basalt_dixon95_table5"]
    target_concentration: ArrayLike = 32200
    test_fugacity_H2O_dixon_table5: ArrayLike = 993
    check_values.concentration(
        function_name,
        solubility_model,
        target_concentration,
        test_fugacity_H2O_dixon_table5,
        TEST_TEMPERATURE,
        TEST_PRESSURE,
        TEST_FO2,
        rtol=0.02,
        pinned=32623.254965718486,
    )


def test_H2O_basalt_mitchell(check_values) -> None:
    """Tests H2O in basaltic melt :cite:p:`MGO17`.

    Reference Parameters (fH2O and H2O Conc) from Figure 7, Maroon Point from 'This Study'.
    """

    function_name: str = inspect.currentframe().f_code.co_name  # type: ignore
    solubility_model: Solubility = solubility_models["H2O_basalt_mitchell17"]
    target_concentration: ArrayLike = 202247
    test_fugacity_H2O_mitchell_basalt: ArrayLike = 20600.63
    check_values.concentration(
        function_name,
        solubility_model,
        target_concentration,
        test_fugacity_H2O_mitchell_basalt,
        TEST_TEMPERATURE,
        TEST_PRESSURE,
        TEST_FO2,
        rtol=0.02,
        pinned=199156.85643141632,
    )


def test_H2O_basalt_moore(check_values) -> None:
    """Tests H2O in MORB liquid :cite:p:`MVC98`.

    Reference Parameters (P, T, fH2O and measured H2O Conc) from Table 2, experiment 17H on the
    MORB TT152-21-35 of :cite:t:`DSH95`. The model reproduces it within 0.12 wt%.
    """

    function_name: str = inspect.currentframe().f_code.co_name  # type: ignore
    solubility_model: Solubility = solubility_models["H2O_basalt_moore98"]
    target_concentration: ArrayLike = 25600
    test_fugacity_H2O_moore_basalt: ArrayLike = 711
    test_temperature_moore_basalt: ArrayLike = 1200 + 273.15
    test_pressure_moore_basalt: ArrayLike = 717
    check_values.concentration(
        function_name,
        solubility_model,
        target_concentration,
        test_fugacity_H2O_moore_basalt,
        test_temperature_moore_basalt,
        test_pressure_moore_basalt,
        TEST_FO2,
        rtol=0.1,
        pinned=26752.41892618175,
    )


def test_H2O_basalt_duan(check_values) -> None:
    """Tests H2O in basalt with a pure H2O fluid :cite:p:`D14`.

    Experiment 205 of :cite:t:`HBO64` on their basalt (total iron as FeO), from
    :cite:t:`MVC98{Table 2}`: 9.40 wt% H2O at 6067 bar, 1100 C and fH2O 7687 bar. It is in the
    calibration of :cite:t:`D14`, and the model reproduces it within 0.6 wt%. The library law
    (MORB of :cite:t:`DSH95`) uses the same code with another composition.
    """

    function_name: str = inspect.currentframe().f_code.co_name  # type: ignore
    solubility_model: Solubility = _H2O_duan14(
        sio2=50.71, tio2=1.7, al2o3=14.48, feo=13.47, mno=0.22, mgo=4.68, cao=8.83, na2o=3.16,
        k2o=0.77,
    )  # fmt: skip
    check_values.concentration(
        function_name,
        solubility_model,
        94000,
        7687,
        1100 + 273.15,
        6067,
        TEST_FO2,
        rtol=0.07,
        pinned=99766.45916979427,
    )


def test_H2O_rhyolite_duan_program(check_values) -> None:
    """Tests H2O in rhyolite with a pure H2O fluid against the program of :cite:t:`D14`.

    The C program of :cite:t:`Y23` gives 15.730 wt% H2O for the EDF rhyolite (their Table S4)
    at 12 kbar and 900 C, with fH2O 25100.1 bar from the equation of state of :cite:t:`DZ06`.
    The program prints wt% to three decimals, and the small difference (3e-4) comes from its
    rounded molar masses. This is at high pressure and low temperature, where the solve must
    start below x = 1.
    """

    function_name: str = inspect.currentframe().f_code.co_name  # type: ignore
    solubility_model: Solubility = _H2O_duan14(
        sio2=77.04, tio2=0.11, al2o3=12.76, feo=0.68, mno=0.07, mgo=0.08, cao=0.58, na2o=4.07,
        k2o=4.79,
    )  # fmt: skip
    check_values.concentration(
        function_name,
        solubility_model,
        157300,
        25100.1,
        900 + 273.15,
        12000,
        TEST_FO2,
        rtol=1.0e-3,
        pinned=157258.54716124982,
    )


def test_H2O_lunar_glass_newcombe(check_values) -> None:
    """Tests H2O in lunar basalt :cite:p:`NBB17`.

    Reference Parameters (fH2O and H2O Conc) from Table 2, Average of Experiments LG2 and LG4
    """

    function_name: str = inspect.currentframe().f_code.co_name  # type: ignore
    solubility_model: Solubility = solubility_models["H2O_lunar_glass_newcombe17"]
    target_concentration: ArrayLike = 353.5
    test_fugacity_H2O_newcombe_lunarglass: ArrayLike = 0.27
    check_values.concentration(
        function_name,
        solubility_model,
        target_concentration,
        test_fugacity_H2O_newcombe_lunarglass,
        TEST_TEMPERATURE,
        TEST_PRESSURE,
        TEST_FO2,
        rtol=0.01,
        pinned=354.897210470863,
    )


def test_H2_chachan18(check_values) -> None:
    """Tests H2 solubility :cite:p:`CS18`.

    Evaluating at the calibration fugacity and temperature should recover the calibration mass
    fraction (converted to ppmw) exactly, by construction of the model.
    """
    function_name: str = inspect.currentframe().f_code.co_name  # type: ignore
    solubility_model = cast(_H2_chachan18, solubility_models["H2_chachan18"])
    target_concentration: ArrayLike = solubility_model.X_calibration * 1.0e6
    check_values.concentration(
        function_name,
        solubility_model,
        target_concentration,
        solubility_model.f_calibration,
        solubility_model.T_calibration,
        TEST_PRESSURE,
        TEST_FO2,
        rtol=1e-8,
    )


def test_H2_kite19(check_values) -> None:
    """Tests H2 solubility :cite:p:`KFS19`.

    Evaluating at the calibration fugacity and temperature should recover the calibration mass
    fraction (converted to ppmw) exactly, by construction of the model.
    """
    function_name: str = inspect.currentframe().f_code.co_name  # type: ignore
    solubility_model = cast(_H2_chachan18, solubility_models["H2_kite19"])
    target_concentration: ArrayLike = solubility_model.X_calibration * 1.0e6
    check_values.concentration(
        function_name,
        solubility_model,
        target_concentration,
        solubility_model.f_calibration,
        solubility_model.T_calibration,
        TEST_PRESSURE,
        TEST_FO2,
        rtol=1e-8,
    )


def test_H2O_peridotite_sossi(check_values) -> None:
    """Tests H2O in peridotite liquids :cite:p:`STB23`.

    Reference Parameters (fH2O and H2O Conc) from Table 1, Sample Per-7, using epsilon_3550 of 5.1.
    """

    function_name: str = inspect.currentframe().f_code.co_name  # type: ignore
    solubility_model: Solubility = solubility_models["H2O_peridotite_sossi23"]
    target_concentration: ArrayLike = 42.9
    test_fugacity_H2O_sossi_peridotite: ArrayLike = 0.0038
    check_values.concentration(
        function_name,
        solubility_model,
        target_concentration,
        test_fugacity_H2O_sossi_peridotite,
        TEST_TEMPERATURE,
        TEST_PRESSURE,
        TEST_FO2,
        rtol=0.1,
        pinned=39.88375859920928,
    )
