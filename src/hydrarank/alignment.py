"""Superposition of every frame onto a common binding-site reference frame.

Hydration sites only exist in a frame where the pocket does not move, so all
coordinates are rigid-body fitted onto a reference. The fit uses the
binding-site protein backbone rather than the whole protein (domain motions
would smear the pocket) or the ligand alone (unstable for small or symmetric
ligands, and it would make the protein move instead).

The per-frame RMSD returned by the aligner is a diagnostic that must be
inspected: if this is moving too much, it may be a sign that the alignment
didn't work properly.
In this scenario, the waters turmoil may be an artifact, and the "easy to
displace" flags may not be reliable. However, unstable RMSD may also reflect
genuine flexibility of the binding site.
Therefore, this will be flagged with just a warning rather than an error, and
it is the responsibility of the user to inspect the binding pocket modes and
decide which case applies.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from MDAnalysis import AtomGroup, Universe
from MDAnalysis.analysis.align import rotation_matrix
from MDAnalysis.lib.distances import capped_distance

from hydrarank.exceptions import EmptySelectionError, HydraRankError


@dataclass(frozen=True)
class AlignmentReference:
    """Reference coordinates of the fitting group, centred on the origin."""

    indices: np.ndarray
    positions: np.ndarray
    centroid: np.ndarray
    frame: int

    @property
    def n_atoms(self) -> int:
        return int(self.positions.shape[0])


def select_alignment_group(universe: Universe, ligand: AtomGroup, cutoff: float = 8.0) -> AtomGroup:
    """Backbone alpha carbons of the protein residues lining the ligand."""
    pocket = f"protein and byres (around {cutoff} group ligand)"
    group = universe.select_atoms(f"name CA and {pocket}", ligand=ligand)
    if group.n_atoms == 0:
        group = universe.select_atoms(f"backbone and {pocket}", ligand=ligand)
    if group.n_atoms < 3:
        raise EmptySelectionError(
            f"only {group.n_atoms} backbone atoms found within {cutoff} A of the ligand; "
            "a rigid-body fit needs at least 3. Increase the pocket cutoff or check that "
            "the ligand is not a periodic image away from the protein."
        )
    return group


def select_coordinate_pocket(
    universe: Universe, center: tuple[float, float, float], cutoff: float
) -> tuple[AtomGroup, AtomGroup]:
    """Select protein residues and fit atoms around a point in the current raw frame."""
    protein = universe.select_atoms("protein")
    pairs = capped_distance(
        protein.positions,
        np.asarray(center).reshape(1, 3),
        max_cutoff=cutoff,
        box=universe.dimensions,
        return_distances=False,
    )
    pocket = protein[np.unique(pairs[:, 0])].residues.atoms & protein
    group = pocket.select_atoms("name CA")
    if group.n_atoms < 3:
        group = pocket.select_atoms("backbone")
    if group.n_atoms < 3:
        raise EmptySelectionError(
            f"only {group.n_atoms} backbone atoms found within {cutoff:g} A of pocket_center; "
            "check the coordinates in the first selected frame or increase pocket_cutoff"
        )
    return pocket, group


def map_reference_group(reference_group: AtomGroup, target: Universe) -> AtomGroup:
    """Map reference pocket atoms onto an apo topology by residue id/name and atom name.

    The mapping deliberately requires unique identifiers. Silent sequence alignment or
    nearest-coordinate matching would make an apparently successful apo analysis use the
    wrong pocket when chains, insertions, or residue numbering differ.
    """
    target_protein = target.select_atoms("protein")
    lookup: dict[tuple[int, str, str], list[int]] = {}
    for atom in target_protein:
        key = (int(atom.resid), str(atom.resname), str(atom.name))
        lookup.setdefault(key, []).append(int(atom.ix))

    mapped = []
    for atom in reference_group:
        key = (int(atom.resid), str(atom.resname), str(atom.name))
        candidates = lookup.get(key, [])
        if len(candidates) != 1:
            detail = "missing" if not candidates else f"ambiguous ({len(candidates)} matches)"
            raise HydraRankError(
                "cannot map reference pocket atom "
                f"{atom.resname}{atom.resid}-{atom.name} onto the trajectory topology: {detail}. "
                "Use a reference structure with matching protein residue numbering and one chain."
            )
        mapped.append(candidates[0])
    return target.atoms[np.asarray(mapped, dtype=int)]


def build_reference(group: AtomGroup, frame: int = 0) -> AlignmentReference:
    """Snapshot ``group`` at ``frame`` as the reference, restoring the frame afterwards."""
    universe = group.universe
    original = universe.trajectory.frame
    try:
        universe.trajectory[frame]
        positions = group.positions.astype(np.float64, copy=True)
    finally:
        universe.trajectory[original]

    centroid = positions.mean(axis=0)
    return AlignmentReference(
        indices=group.indices.copy(),
        positions=positions - centroid,
        centroid=centroid,
        frame=frame,
    )


@dataclass(frozen=True)
class RigidMotion:
    """The rotation/translation that maps one frame onto the reference frame."""

    rotation: np.ndarray
    source_centroid: np.ndarray
    target_centroid: np.ndarray
    rmsd: float

    def apply(self, positions: np.ndarray) -> np.ndarray:
        moved = (np.asarray(positions, dtype=np.float64) - self.source_centroid) @ self.rotation.T
        return moved + self.target_centroid


class SiteAligner:
    """Rigid-body fit of arbitrary coordinates onto an :class:`AlignmentReference`."""

    def __init__(self, reference: AlignmentReference):
        self.reference = reference

    def fit(self, fit_positions: np.ndarray) -> RigidMotion:
        """Compute the motion that superposes ``fit_positions`` onto the reference."""
        fit_positions = np.asarray(fit_positions, dtype=np.float64)
        if fit_positions.shape[0] != self.reference.n_atoms:
            raise ValueError(
                f"fitting group has {fit_positions.shape[0]} atoms but the reference has "
                f"{self.reference.n_atoms}"
            )
        centroid = fit_positions.mean(axis=0)
        rotation, rmsd = rotation_matrix(fit_positions - centroid, self.reference.positions)
        return RigidMotion(
            rotation=rotation,
            source_centroid=centroid,
            target_centroid=self.reference.centroid,
            rmsd=float(rmsd),
        )

    def transform(
        self, fit_positions: np.ndarray, positions: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Fit ``fit_positions`` onto the reference and apply the same motion to ``positions``.

        Returns the transformed coordinates and the fit RMSD in angstrom.
        """
        motion = self.fit(fit_positions)
        return motion.apply(positions), motion.rmsd


def iter_alignment_rmsd(
    universe: Universe,
    group: AtomGroup,
    aligner: SiteAligner,
    frames: slice | None = None,
) -> Iterator[tuple[int, float]]:
    """Yield ``(frame_index, fit_rmsd)`` for a quick convergence check."""
    trajectory = universe.trajectory[frames] if frames is not None else universe.trajectory
    for ts in trajectory:
        _, rmsd = aligner.transform(group.positions, group.positions)
        yield ts.frame, rmsd
