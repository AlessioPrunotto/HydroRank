"""Optional GROMACS nonbonded parameters, checked against trajectory atom order."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hydrarank.exceptions import HydraRankError


@dataclass
class ForceField:
    charges: np.ndarray
    type_ids: np.ndarray
    sigma: np.ndarray  # mixed pair parameters, angstrom
    epsilon: np.ndarray  # mixed pair parameters, kcal/mol
    input_hashes: dict[str, str]
    combining_rule: str


def mix_parameters(sigma, epsilon, rule, overrides=None):
    """Mix LJ parameters; overrides map type-index pairs to (sigma, epsilon)."""
    sigma, epsilon = np.asarray(sigma), np.asarray(epsilon)
    if rule == "lorentz":
        mixed = (sigma[:, None] + sigma[None, :]) / 2
    elif rule == "geometric":
        mixed = np.sqrt(sigma[:, None] * sigma[None, :])
    else:
        raise HydraRankError(f"unsupported LJ combining rule: {rule}")
    eps = np.sqrt(epsilon[:, None] * epsilon[None, :])
    for (a, b), (sig, ep) in (overrides or {}).items():
        mixed[a, b] = mixed[b, a] = sig
        eps[a, b] = eps[b, a] = ep
    return mixed, eps


def load_forcefield(path, universe):
    """Read all includes with ParmEd, retaining their hashes for cache provenance."""
    try:
        import parmed
    except ImportError:
        raise HydraRankError("energy analysis requires 'uv sync --extra energies'") from None
    path = Path(path).expanduser().resolve()
    if path.suffix != ".top":
        raise HydraRankError("energy force-field topology must be a GROMACS .top file")
    try:
        structure = parmed.load_file(str(path))
    except Exception as error:
        raise HydraRankError(f"cannot read energy force field: {error}") from error
    if structure.defaults.nbfunc != 1 or structure.defaults.comb_rule not in (2, 3):
        raise HydraRankError("energy analysis supports LJ 12-6 with combination rules 2 or 3")
    if len(structure.atoms) != len(universe.atoms):
        raise HydraRankError("force-field and trajectory atom counts differ")
    for atom, other in zip(structure.atoms, universe.atoms, strict=True):
        if (atom.name, atom.residue.name.upper(), atom.residue.idx) != (
            other.name,
            other.resname.upper(),
            other.resindex,
        ):
            raise HydraRankError(f"force-field atom order/identity mismatch at atom {other.index}")
    try:
        if not np.array_equal([a.type for a in structure.atoms], universe.atoms.types):
            raise HydraRankError("force-field and trajectory atom types differ")
    except AttributeError:
        pass
    charges = np.array([a.charge for a in structure.atoms], dtype=float)
    try:
        if not np.allclose(charges, universe.atoms.charges, atol=1e-5, rtol=0):
            raise HydraRankError("force-field and trajectory charges differ")
    except AttributeError:
        pass
    names = sorted({a.type for a in structure.atoms})
    lookup = {name: i for i, name in enumerate(names)}
    types = structure.parameterset.atom_types
    sig = np.array([types[name].sigma for name in names])
    eps = np.array([types[name].epsilon for name in names])
    if (
        not all(np.isfinite(v).all() for v in (charges, sig, eps))
        or np.any(sig < 0)
        or np.any(eps < 0)
    ):
        raise HydraRankError("non-finite or negative force-field parameters")
    overrides = {
        (lookup[a], lookup[b]): (rmin / 2 ** (1 / 6), epsilon)
        for (a, b), (epsilon, rmin) in structure.parameterset.nbfix_types.items()
        if a in lookup and b in lookup
    }
    sigma, epsilon = mix_parameters(sig, eps, structure.combining_rule, overrides)
    if (
        not np.isfinite(sigma).all()
        or not np.isfinite(epsilon).all()
        or np.any(sigma < 0)
        or np.any(epsilon < 0)
    ):
        raise HydraRankError("non-finite or negative explicit pair parameters")
    # Follow the same active preprocessor tree, including nested includes.
    from parmed.gromacs import GROMACS_TOPDIR
    from parmed.gromacs._cpp import CPreProcessor

    includes = {path}
    with CPreProcessor(str(path), includes=[GROMACS_TOPDIR]) as preprocessor:
        section = None
        for _line in preprocessor:
            section_match = re.match(r"\s*\[\s*(\w+)\s*\]", _line)
            if section_match:
                section = section_match.group(1)
            elif section == "nonbond_params":
                words = _line.split(";", 1)[0].split()
                if words and (len(words) != 5 or words[2] != "1"):
                    raise HydraRankError("unsupported explicit nonbonded pair function")
            if re.match(
                r"\s*\[\s*(polarization|thole_polarization|water_polarization)\s*\]", _line
            ):
                raise HydraRankError("polarizable nonbonded interactions are unsupported")
            current = preprocessor
            while current is not None:
                if current.filename:
                    includes.add(Path(current.filename).resolve())
                current = current._includefile
    # Hash existing inactive/empty includes too: becoming active or acquiring
    # parameters must invalidate a previous result. Missing inactive files do not
    # affect parsing; ParmEd has already rejected missing active includes.
    pending = list(includes)
    while pending:
        parent = pending.pop()
        for name in re.findall(
            r'^\s*#\s*include\s*["<]([^">]+)[">]', parent.read_text(), flags=re.MULTILINE
        ):
            for directory in (parent.parent, path.parent, Path(GROMACS_TOPDIR)):
                candidate = (directory / name).resolve()
                if candidate.is_file():
                    if candidate not in includes:
                        includes.add(candidate)
                        pending.append(candidate)
                    break
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in includes}
    return ForceField(
        charges,
        np.array([lookup[a.type] for a in structure.atoms]),
        sigma,
        epsilon,
        hashes,
        structure.combining_rule,
    )
