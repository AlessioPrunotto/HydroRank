from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hydrarank.energy import (
    COULOMB,
    EnergyResult,
    bulk_diagnostics,
    calculate_energies,
    water_pair_energies,
)
from hydrarank.exceptions import HydraRankError
from hydrarank.forcefield import ForceField


def test_pair_energy_pbc_exclusions_and_allocation():
    # Target has two sites (one can represent a charged virtual site).
    positions = np.array([[0, 0, 0], [1, 0, 0], [9, 0, 0], [3, 0, 0]], dtype=float)
    ff = ForceField(
        np.array([0.0, 1.0, -1.0, 1.0]),
        np.zeros(4, dtype=int),
        np.array([[2.0]]),
        np.array([[0.5]]),
        {},
        "lorentz",
    )
    water = np.array([True, True, False, True])
    e = water_pair_energies(positions, [10, 10, 10, 90, 90, 90], [0, 1], water, ff, 1)
    assert e[0] == pytest.approx(-COULOMB / 2)
    assert e[2] == pytest.approx(COULOMB / 2)

    def lj(r):
        return 2 * ((2 / r) ** 12 - (2 / r) ** 6)

    assert e[1] == pytest.approx(lj(1) + lj(2), rel=3e-6)
    assert e[3] == pytest.approx(lj(3) + lj(2), rel=3e-6)
    result = EnergyResult(e[None], {"mean": -5, "valid": True}, {})
    assert result.allocated[0] == pytest.approx(e[:2].sum() + 0.5 * e[2:].sum())
    row = result.site_rows(np.array([0]), 1, np.array([4.0]))[0]
    assert row["delta_e"] == pytest.approx(result.allocated[0] + 5)
    assert row["excess_free_energy"] == pytest.approx(row["delta_e"] + 4)
    assert water_pair_energies(
        positions + 10, [10, 10, 10, 90, 90, 90], [0, 1], water, ff
    ) == pytest.approx(e)


def test_pair_energy_triclinic_image_and_invalid_geometry():
    from MDAnalysis.lib.mdamath import triclinic_vectors

    box = [20, 22, 24, 80, 75, 70]
    pos = np.array([[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]])
    ff = ForceField(
        np.array([1.0, -1.0]),
        np.zeros(2, dtype=int),
        np.zeros((1, 1)),
        np.zeros((1, 1)),
        {},
        "lorentz",
    )
    e = water_pair_energies(pos, box, [0], np.array([True, False]), ff)
    assert e[0] == pytest.approx(-COULOMB / np.sqrt(27), rel=1e-6)
    pos[1] += triclinic_vectors(box)[1]
    assert water_pair_energies(pos, box, [0], np.array([True, False]), ff) == pytest.approx(
        e, rel=1e-6
    )
    with pytest.raises(HydraRankError, match="periodic box"):
        water_pair_energies(pos, None, [0], np.array([True, False]), ff)
    pos[1] = pos[0]
    with pytest.raises(HydraRankError, match="overlapping"):
        water_pair_energies(pos, box, [0], np.array([True, False]), ff)


def test_bulk_diagnostics_screening():
    samples = {d: [(b, -10 + b * 0.01) for b in range(5)] for d in [10.0, 12.0, 15.0]}
    assert bulk_diagnostics(samples, list(samples), 15.0)["valid"]
    samples[15.0] = [(0, -10)]
    assert not bulk_diagnostics(samples, list(samples), 15.0)["valid"]
    samples[15.0] = [(b, -10 + b) for b in range(5)]
    assert not bulk_diagnostics(samples, list(samples), 15.0)["valid"]
    samples[15.0] = [(b, -11) for b in range(5)]
    assert "sensitivity" in " ".join(bulk_diagnostics(samples, list(samples), 15.0)["warnings"])


def test_real_demo_second_pass_cache_and_time_validation(tmp_path):
    pytest.importorskip("parmed")
    from hydrarank.config import PreprocessConfig
    from hydrarank.io import load_universe
    from hydrarank.preprocess import run_preprocess

    root = Path(__file__).resolve().parents[1]
    if not (root / "sample_traj/3rlp/charmm-gui-8947372302/gromacs/topol.top").exists():
        pytest.skip("optional full-system force-field inputs are not distributed with the demo")
    config = replace(
        PreprocessConfig.from_yaml(root / "examples/hsp90_demo.yaml"),
        stop=5,
        energies=True,
        bulk_stride=1,
        bulk_samples=1,
        forcefield_topology=root / "sample_traj/3rlp/charmm-gui-8947372302/gromacs/topol.top",
    )
    observations = run_preprocess(load_universe(config), config)
    path = tmp_path / "energies.npz"
    first = calculate_energies(config, observations, path)
    second = calculate_energies(config, observations, path)
    assert not first.cache_reused and second.cache_reused
    assert first.values == pytest.approx(second.values)
    third = calculate_energies(replace(config, bulk_samples=2), observations, path)
    assert not third.cache_reused
    observations.times += 1
    with pytest.raises(HydraRankError, match="time"):
        calculate_energies(config, observations, force=True)


def test_numpy_fallback_agrees_with_compiled_kernel(monkeypatch):
    import hydrarank.energy as energy

    rng = np.random.default_rng(54)
    positions = rng.uniform(0, 20, (40, 3))
    ff = ForceField(
        rng.normal(size=40),
        np.zeros(40, dtype=int),
        np.array([[1.0]]),
        np.array([[0.01]]),
        {},
        "lorentz",
    )
    mask = np.arange(40) >= 5
    target = np.array([5, 6, 7, 8])
    box = [20, 20, 20, 90, 90, 90]
    compiled = water_pair_energies(positions, box, target, mask, ff)
    monkeypatch.setattr(energy, "_compiled_pairs", None)
    fallback = water_pair_energies(positions, box, target, mask, ff, batch_size=1)
    assert fallback == pytest.approx(compiled, rel=1e-5, abs=1e-4)


def test_energy_api_requires_parameters_before_reading_trajectory():
    from hydrarank.config import PreprocessConfig

    with pytest.raises(HydraRankError, match="forcefield_topology"):
        calculate_energies(PreprocessConfig(topology="missing.tpr"), None)
