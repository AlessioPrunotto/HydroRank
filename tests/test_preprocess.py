import numpy as np
import pytest

import hydrarank.preprocess as preprocess
from hydrarank.config import PreprocessConfig
from hydrarank.data import WaterObservations
from hydrarank.exceptions import HydraRankError
from hydrarank.preprocess import prepare_system, run_preprocess


@pytest.fixture
def config(tmp_path):
    return PreprocessConfig(
        topology=tmp_path / "top.psf",
        ligand_selection="resname LIG",
        water_cutoff=5.0,
        pocket_cutoff=10.0,
    )


def test_prepare_system_sets_everything_up(pocket_system, config):
    system = prepare_system(pocket_system, config)

    assert system.ligand.n_atoms == 4
    assert system.ligand_heavy.n_atoms == 4
    assert {"O1", "N1", "S1"} <= set(system.ligand_heavy.names)
    assert system.water.n_waters == 2
    assert system.oxygens.n_atoms == 2
    assert system.fit_group.n_atoms == 4
    assert system.reference_frame == 0
    assert system.ligand_reference.shape == (4, 3)
    assert pocket_system.trajectory.transformations


def test_apo_system_uses_external_ligand_only_as_spatial_reference(
    apo_pocket_system, pocket_system, monkeypatch, tmp_path
):
    config = PreprocessConfig(
        topology=tmp_path / "apo.psf",
        reference_structure=tmp_path / "bound-reference.pdb",
        reference_ligand_selection="resname LIG",
        water_cutoff=5.0,
        pocket_cutoff=10.0,
    )
    monkeypatch.setattr(preprocess, "load_reference_universe", lambda config: pocket_system)

    system = prepare_system(apo_pocket_system, config)
    assert system.ligand is None
    assert system.ligand_heavy is None
    assert system.ligand_reference.shape == (4, 3)
    assert system.fit_group.n_atoms == 4
    assert set(system.polar.heavy.resnames) == {"ALA"}


def test_apo_preprocessing_records_external_reference(
    apo_pocket_system, pocket_system, monkeypatch, tmp_path
):
    config = PreprocessConfig(
        topology=tmp_path / "apo.psf",
        reference_structure=tmp_path / "bound-reference.pdb",
        reference_ligand_selection="resname LIG",
        water_cutoff=5.0,
        pocket_cutoff=10.0,
    )
    monkeypatch.setattr(preprocess, "load_reference_universe", lambda config: pocket_system)
    observations = run_preprocess(apo_pocket_system, config)
    assert observations.n_observations == 8
    assert observations.metadata["reference_ligand_selection"] == "resname LIG"
    assert observations.metadata["ligand_selection"] is None


def test_coordinate_pocket_tracks_rigid_motion_and_pbc(apo_pocket_system, tmp_path):
    universe = apo_pocket_system
    coords = universe.trajectory.coordinate_array
    base = coords[0].copy()
    base[5:10, 1] += 1.0  # non-collinear backbone fit
    # Connect the synthetic residues so they can be made whole across boundaries.
    universe.add_bonds([(2, 5), (7, 10), (12, 15)])
    center = base[20].copy()
    shift = np.array([8, -2, 1])
    coords[0] = base
    coords[1] = base + shift
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    coords[2] = (base @ rotation.T + [75, 1, 0]) % 50
    coords[3] = (base @ rotation.T + [76, 2, 1]) % 50
    config = PreprocessConfig(
        topology=tmp_path / "apo.psf",
        pocket_center=tuple(center + shift),
        start=1,
        water_cutoff=1.0,
        pocket_cutoff=10.0,
    )
    observations = run_preprocess(universe, config, collect_qc=True)
    assert list(observations.frames) == [1, 2, 3]
    assert observations.n_observations == 3
    assert len(np.unique(observations.water_id)) == 1
    assert observations.ligand_reference.shape == (1, 3)
    assert np.allclose(observations.oxygen, observations.ligand_reference, atol=1e-4)
    assert np.allclose(observations.fit_rmsd, 0, atol=1e-4)
    assert observations.metadata["pocket_center"] == list(config.pocket_center)
    assert observations.metadata["reference_frame"] == 1
    assert max(observations.metadata["qc_longest_bond"]) < 3.0
    loaded = WaterObservations.load(observations.save(tmp_path / "coord.npz"))
    assert loaded.metadata["pocket_center"] == list(config.pocket_center)
    assert np.allclose(loaded.ligand_reference, observations.ligand_reference)


def test_coordinate_pocket_rejects_empty_fit(apo_pocket_system, tmp_path):
    config = PreprocessConfig(topology=tmp_path / "apo.psf", pocket_center=(0, 0, 0))
    with pytest.raises(HydraRankError, match="pocket_center"):
        prepare_system(apo_pocket_system, config)


def test_coordinate_pocket_point_mapped_from_wrapped_reference(apo_pocket_system, tmp_path):
    universe = apo_pocket_system
    coords = universe.trajectory.coordinate_array
    base = coords[0].copy()
    base[5:10, 1] += 1.0
    universe.add_bonds([(2, 5), (7, 10), (12, 15)])
    # Place the protein across the x boundary and give the point in its wrapped image.
    wrapped = (base + [26, 0, 0]) % 50
    coords[:] = wrapped
    config = PreprocessConfig(
        topology=tmp_path / "apo.psf",
        pocket_center=tuple(wrapped[20]),
        water_cutoff=1.0,
        pocket_cutoff=10.0,
    )
    system = prepare_system(universe, config)
    assert system.ligand is None and system.ligand_heavy is None
    assert set(system.polar.heavy.resnames) == {"ALA"}
    assert system.fit_group.n_atoms == 4
    assert np.allclose(system.ligand_reference[0], system.oxygens.positions[0], atol=1e-4)


def test_observations_have_one_row_per_water_and_frame(pocket_system, config):
    observations = run_preprocess(pocket_system, config)

    assert observations.n_frames == 4
    assert observations.n_observations == 8  # 2 waters x 4 frames
    assert observations.hydrogen.shape == (8, 2, 3)
    assert set(observations.frame) == {0, 1, 2, 3}
    assert set(observations.resid) == {6, 7}
    assert len(np.unique(observations.water_id)) == 2
    assert np.allclose(observations.fit_rmsd, 0.0, atol=1e-6)


def test_water_identity_remains_unique_when_resids_repeat(pocket_system, config):
    pocket_system.residues[-2:].resids = 99
    observations = run_preprocess(pocket_system, config)

    assert set(observations.resid) == {99}
    assert len(np.unique(observations.water_id)) == 2


def test_virtual_site_never_enters_the_observations(pocket_system, config):
    observations = run_preprocess(pocket_system, config)
    # the OPC virtual site sits on top of the oxygen; hydrogens must be ~0.9 A away
    distances = np.linalg.norm(observations.hydrogen - observations.oxygen[:, None, :], axis=2)
    assert np.all(distances > 0.5)


def test_shell_is_defined_against_the_reference_ligand_pose(pocket_system, config):
    observations = run_preprocess(pocket_system, config)
    distances = np.linalg.norm(
        observations.oxygen[:, None, :] - observations.ligand_reference[None], axis=2
    )
    assert np.all(distances.min(axis=1) <= config.water_cutoff + 1e-6)


def test_tight_cutoff_yields_no_observations(pocket_system, tmp_path):
    config = PreprocessConfig(
        topology=tmp_path / "top.psf",
        ligand_selection="resname LIG",
        water_cutoff=0.5,
        pocket_cutoff=10.0,
    )
    observations = run_preprocess(pocket_system, config)
    assert observations.n_observations == 0
    assert observations.oxygen.shape == (0, 3)
    assert observations.n_frames == 4


def test_frame_range_is_honoured(pocket_system, tmp_path):
    config = PreprocessConfig(
        topology=tmp_path / "top.psf",
        ligand_selection="resname LIG",
        pocket_cutoff=10.0,
        start=1,
        step=2,
    )
    observations = run_preprocess(pocket_system, config)
    assert list(observations.frames) == [1, 3]
    assert set(observations.frame) <= {0, 1}


def test_progress_callback_receives_each_processed_frame(pocket_system, config):
    updates = []
    run_preprocess(
        pocket_system, config, progress=lambda current, total: updates.append((current, total))
    )
    assert updates == [(1, 4), (2, 4), (3, 4), (4, 4)]


def test_observations_survive_a_roundtrip(pocket_system, config, tmp_path):
    observations = run_preprocess(pocket_system, config)
    loaded = WaterObservations.load(observations.save(tmp_path / "obs.npz"))
    assert np.allclose(loaded.oxygen, observations.oxygen)
    assert loaded.metadata["water_cutoff"] == 5.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"water_cutoff": 25.0, "pocket_cutoff": 25.0},
        {"pocket_cutoff": 25.0},
        {"hbond_distance": 25.0},
        {"enclosure_radius": 25.0},
    ],
)
def test_every_spatial_cutoff_is_validated_against_the_box(pocket_system, tmp_path, kwargs):
    values = {
        "topology": tmp_path / "top.psf",
        "ligand_selection": "resname LIG",
        "pocket_cutoff": 10.0,
    }
    values.update(kwargs)
    config = PreprocessConfig(**values)
    with pytest.raises(HydraRankError, match="minimum-image"):
        prepare_system(pocket_system, config)
