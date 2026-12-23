import pytest

from hydrarank.exceptions import HydraRankError
from hydrarank.forcefield import load_forcefield, mix_parameters


def test_mixing_and_override():
    sigma, eps = mix_parameters([2, 8], [1, 9], "lorentz", {(0, 1): (4, 2)})
    assert sigma[0, 1] == sigma[1, 0] == 4
    assert eps[0, 1] == eps[1, 0] == 2
    sigma, eps = mix_parameters([2, 8], [1, 9], "geometric")
    assert sigma[0, 1] == 4
    assert eps[0, 1] == 3
    with pytest.raises(HydraRankError, match="combining rule"):
        mix_parameters([1], [1], "unknown")


def test_gromacs_includes_units_mapping_and_overrides(tmp_path):
    pytest.importorskip("parmed")
    import MDAnalysis as mda

    include = tmp_path / "ff.itp"
    include.write_text("""[ defaults ]
1 2 yes 1 1
[ atomtypes ]
A 6 12 0 A 0.2 4.184
B 8 16 0 A 0.4 16.736
[ nonbond_params ]
A B 1 0.3 8.368
""")
    top = tmp_path / "test.top"
    top.write_text("""#include "ff.itp"
[ moleculetype ]
X 1
[ atoms ]
1 A 1 LIG C 1 0.5 12
2 B 1 LIG O 1 -0.5 16
[ system ]
Test
[ molecules ]
X 1
""")
    u = mda.Universe.empty(2, n_residues=1, trajectory=True)
    u.add_TopologyAttr("names", ["C", "O"])
    u.add_TopologyAttr("resnames", ["LIG"])
    u.add_TopologyAttr("charges", [0.5, -0.5])
    ff = load_forcefield(top, u)
    assert ff.charges == pytest.approx([0.5, -0.5])
    assert ff.sigma[0, 0] == pytest.approx(2)
    assert ff.sigma[0, 1] == pytest.approx(3)
    assert ff.epsilon[0, 1] == pytest.approx(2)
    assert str(include) in ff.input_hashes
    u.atoms[0].name = "BAD"
    with pytest.raises(HydraRankError, match="identity"):
        load_forcefield(top, u)
    u.atoms[0].name = "C"
    u.atoms.charges = [1, -1]
    with pytest.raises(HydraRankError, match="charges"):
        load_forcefield(top, u)
    u.atoms.charges = [0.5, -0.5]
    u.add_TopologyAttr("types", ["BAD", "B"])
    with pytest.raises(HydraRankError, match="atom types"):
        load_forcefield(top, u)


def test_unsupported_pair_functions_are_rejected(tmp_path):
    pytest.importorskip("parmed")
    import MDAnalysis as mda

    top = tmp_path / "bad.top"
    top.write_text("""[ defaults ]
1 2 yes 1 1
[ atomtypes ]
A 6 12 0 A 0.2 4.184
[ nonbond_params ]
A A 2 0.2 4.184
[ moleculetype ]
X 1
[ atoms ]
1 A 1 LIG C 1 0 12
[ system ]
Test
[ molecules ]
X 1
""")
    u = mda.Universe.empty(1, trajectory=True)
    u.add_TopologyAttr("names", ["C"])
    u.add_TopologyAttr("resnames", ["LIG"])
    with pytest.raises(HydraRankError, match="pair function"):
        load_forcefield(top, u)
