"""Explicit minimum-image pair energies; no PME, tail correction, or energy cutoff.

Nonwater interactions are fully allocated to a water; water-water interactions
are half allocated. These are local excess-energy proxies, not displacement enthalpies.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from MDAnalysis.lib.distances import capped_distance, distance_array

from hydrarank.exceptions import HydraRankError
from hydrarank.forcefield import load_forcefield
from hydrarank.io import load_universe
from hydrarank.selections import analyse_water_topology, select_water

COULOMB = 332.0637133  # kcal angstrom / (mol e^2)
COMPONENTS = ("e_nonwater_elec", "e_nonwater_lj", "e_waterwater_elec", "e_waterwater_lj")
CONVENTION = "minimum-image/full-nonwater/half-waterwater/v1"


def _orthogonal_pairs(positions, lengths, target_atoms, water_mask, charges, types, sigma, epsilon):
    # A compiled scalar reduction avoids allocating several pair matrices per water.
    values = np.zeros(4)
    for atom in target_atoms:
        for other in range(len(positions)):
            same = False
            for own in target_atoms:
                if own == other:
                    same = True
                    break
            if same:
                continue
            charge = COULOMB * charges[atom] * charges[other]
            eps = epsilon[types[atom], types[other]]
            if charge == 0 and eps == 0:
                continue
            r2 = 0.0
            for axis in range(3):
                delta = positions[atom, axis] * 1.0 - positions[other, axis] * 1.0
                delta -= lengths[axis] * np.rint(delta / lengths[axis])
                r2 += delta * delta
            if r2 <= 1e-16:
                raise ValueError("overlapping intermolecular atoms in energy calculation")
            sig = sigma[types[atom], types[other]]
            ratio2 = sig * sig / r2
            ratio6 = ratio2 * ratio2 * ratio2
            slot = 2 if water_mask[other] else 0
            values[slot] += charge / np.sqrt(r2)
            values[slot + 1] += 4 * eps * ratio6 * (ratio6 - 1)
    return values


try:
    from numba import njit
except ImportError:
    _compiled_pairs = None
else:
    _compiled_pairs = njit(cache=True)(_orthogonal_pairs)


@dataclass
class EnergyResult:
    values: np.ndarray  # observation x four full interaction components
    bulk: dict
    provenance: dict
    cache_reused: bool = False

    @property
    def allocated(self):
        return self.values[:, :2].sum(axis=1) + 0.5 * self.values[:, 2:].sum(axis=1)

    def site_rows(self, labels, n_sites, entropy_cost):
        rows = []
        for site in range(n_sites):
            members = labels == site
            means = self.values[members].mean(axis=0) if members.any() else np.full(4, np.nan)
            allocated = float(means[:2].sum() + 0.5 * means[2:].sum())
            delta = allocated - self.bulk["mean"] if self.bulk["valid"] else float("nan")
            rows.append(
                {
                    **dict(zip(COMPONENTS, means.tolist(), strict=True)),
                    "e_allocated": allocated,
                    "delta_e": delta,
                    "excess_free_energy": delta + float(entropy_cost[site]),
                }
            )
        return rows

    def to_dict(self):
        return {
            "units": "kcal/mol",
            "bulk_reference": self.bulk,
            "provenance": self.provenance,
            "cache_reused": self.cache_reused,
        }


def water_pair_energies(positions, box, target_atoms, water_mask, ff, batch_size=8):
    """One target molecule at a time, batching its interaction sites for bounded memory."""
    positions = np.asarray(positions)
    if box is None or not np.isfinite(box).all() or np.any(np.asarray(box)[:3] <= 0):
        raise HydraRankError("energy calculation requires a valid periodic box")
    if not np.isfinite(positions).all():
        raise HydraRankError("energy coordinates contain non-finite values")
    if _compiled_pairs is not None and np.allclose(np.asarray(box)[3:], 90, atol=1e-5, rtol=0):
        try:
            return _compiled_pairs(
                positions,
                np.asarray(box)[:3].astype(float),
                np.asarray(target_atoms, dtype=np.int64),
                water_mask,
                ff.charges,
                ff.type_ids,
                ff.sigma,
                ff.epsilon,
            )
        except ValueError as error:
            raise HydraRankError(str(error)) from error
    values = np.zeros(4)
    other = np.ones(len(positions), dtype=bool)
    other[target_atoms] = False
    indices = np.flatnonzero(other)
    water = water_mask[indices]
    types = ff.type_ids[indices]
    for start in range(0, len(target_atoms), batch_size):
        target = np.asarray(target_atoms[start : start + batch_size])
        r = distance_array(positions[target], positions[indices], box=box)
        if np.any(r <= 1e-8):
            raise HydraRankError("overlapping intermolecular atoms in energy calculation")
        sig = ff.sigma[ff.type_ids[target, None], types[None, :]]
        eps = ff.epsilon[ff.type_ids[target, None], types[None, :]]
        ratio6 = (sig / r) ** 6
        lj = 4 * eps * ratio6 * (ratio6 - 1)
        elec = COULOMB * ff.charges[target, None] * ff.charges[indices][None, :] / r
        values += [
            elec[:, ~water].sum(),
            lj[:, ~water].sum(),
            elec[:, water].sum(),
            lj[:, water].sum(),
        ]
    return values


def bulk_diagnostics(samples, distances, selected_distance, tolerance=0.5):
    """Screen reference block stability and distance sensitivity, without claiming convergence."""
    means, blocks, counts = {}, {}, {}
    for distance in distances:
        distance = float(distance)
        entries = samples[distance]
        means[str(distance)] = float(np.mean([v for _, v in entries])) if entries else float("nan")
        blocks[str(distance)] = [
            float(np.mean([v for b, v in entries if b == block]))
            if any(b == block for b, _ in entries)
            else float("nan")
            for block in range(5)
        ]
        counts[str(distance)] = len(entries)
    key = str(float(selected_distance))
    reasons = []
    if not np.isfinite(blocks[key]).all():
        reasons.append("bulk reference lacks samples in all five trajectory blocks")
    elif np.ptp(blocks[key]) > tolerance:
        reasons.append("bulk reference block variation exceeds 0.5 kcal/mol")
    if not np.isfinite(list(means.values())).all():
        reasons.append("bulk reference distance sensitivity lacks samples")
    elif np.ptp(list(means.values())) > tolerance:
        reasons.append("bulk reference distance sensitivity exceeds 0.5 kcal/mol")
    return {
        "mean": means[key],
        "count": counts[key],
        "block_means": blocks[key],
        "exclusion_distance_A": selected_distance,
        "distance_means": means,
        "distance_counts": counts,
        "distance_block_means": blocks,
        "valid": not reasons,
        "warnings": reasons,
        "screening_tolerance_kcal_mol": tolerance,
    }


def calculate_energies(config, observations, cache_path=None, force=False, progress=None):
    """Revisit original frames and match cached observations by unique residue identity."""
    if config.forcefield_topology is None:
        raise HydraRankError("energy analysis requires forcefield_topology")
    universe = load_universe(config)  # fresh universe: no alignment/PBC transformations
    ff = load_forcefield(config.forcefield_topology, universe)
    water = analyse_water_topology(select_water(universe, config.water_resnames))
    groups = {
        int(identity): universe.residues[int(identity)].atoms.indices
        for identity in water.resindices
    }
    water_mask = np.zeros(len(universe.atoms), dtype=bool)
    for indices in groups.values():
        water_mask[indices] = True
    if not np.isin(observations.water_id, water.resindices).all():
        raise HydraRankError("cached water identity is not present in the energy topology")
    if not np.array_equal(universe.residues.resids[observations.water_id], observations.resid):
        raise HydraRankError(
            "cached water identity/residue numbering differs; rebuild observations"
        )
    if not (~water_mask).any():
        raise HydraRankError("bulk exclusion requires nonwater atoms")
    identity_hash = hashlib.sha256()
    for array in (
        observations.frame,
        observations.water_id,
        observations.frames,
        observations.times,
        observations.oxygen,
        observations.hydrogen,
    ):
        identity_hash.update(np.ascontiguousarray(array).tobytes())
    signatures = []
    for path in (config.topology, *config.trajectory):
        path = Path(path).resolve()
        stat = path.stat()
        signatures.append((str(path), stat.st_size, stat.st_mtime_ns))
    provenance = {
        "convention": CONVENTION,
        "coulomb_constant": COULOMB,
        "inputs": signatures,
        "forcefield_sha256": ff.input_hashes,
        "observations_sha256": identity_hash.hexdigest(),
        "bulk_distance": config.bulk_distance,
        "bulk_stride": config.bulk_stride,
        "bulk_samples": config.bulk_samples,
        "water_resnames": config.water_resnames,
        "combining_rule": ff.combining_rule,
        "batch_size": config.energy_batch_size,
        "kernel": "numba-orthogonal/numpy-triclinic" if _compiled_pairs is not None else "numpy",
    }
    key = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    if cache_path and Path(cache_path).is_file() and not force:
        with np.load(cache_path, allow_pickle=False) as cached:
            meta = json.loads(str(cached["metadata"]))
            values = cached["values"]
            if (
                meta["key"] == key
                and values.shape == (observations.n_observations, 4)
                and np.isfinite(values).all()
            ):
                return EnergyResult(values, meta["bulk"], provenance, True)
    values = np.zeros((observations.n_observations, 4))
    distances = sorted({float(d) for d in (10, 12, 15, config.bulk_distance)})
    samples = {d: [] for d in distances}
    order = np.argsort(observations.frame, kind="stable")
    boundaries = np.searchsorted(observations.frame[order], np.arange(observations.n_frames + 1))
    for frame, source in enumerate(observations.frames):
        ts = universe.trajectory[int(source)]
        if not np.isclose(ts.time, observations.times[frame], atol=1e-3):
            raise HydraRankError("energy trajectory time does not match cached observations")
        members = order[boundaries[frame] : boundaries[frame + 1]]
        frame_values = {}

        def evaluate(identity, frame_values=frame_values, ts=ts):
            identity = int(identity)
            if identity not in groups:
                raise HydraRankError(f"cached water identity {identity} not present in topology")
            if identity not in frame_values:
                frame_values[identity] = water_pair_energies(
                    ts.positions,
                    ts.dimensions,
                    groups[identity],
                    water_mask,
                    ff,
                    config.energy_batch_size,
                )
            return frame_values[identity]

        for index in members:
            values[index] = evaluate(observations.water_id[index])
        if frame % config.bulk_stride == 0:
            pairs = capped_distance(
                ts.positions[water.oxygen_ix],
                ts.positions[~water_mask],
                max_cutoff=max(distances),
                box=ts.dimensions,
                return_distances=True,
            )
            nearest = np.full(len(water.oxygen_ix), np.inf)
            if len(pairs[0]):
                np.minimum.at(nearest, pairs[0][:, 0], pairs[1])
            block = min(4, frame * 5 // observations.n_frames)
            for distance in distances:
                candidates = np.flatnonzero(nearest >= distance)
                # Stable, evenly spread selection avoids bias towards the first residue IDs.
                if len(candidates) > config.bulk_samples:
                    candidates = candidates[
                        np.linspace(0, len(candidates) - 1, config.bulk_samples, dtype=int)
                    ]
                for candidate in candidates:
                    e = evaluate(water.resindices[candidate])
                    samples[distance].append((block, float(e[:2].sum() + 0.5 * e[2:].sum())))
        if progress:
            progress(frame + 1, observations.n_frames)
    if not np.isfinite(values).all():
        raise HydraRankError("energy calculation produced non-finite values")
    bulk = bulk_diagnostics(samples, distances, config.bulk_distance)
    result = EnergyResult(values, bulk, provenance)
    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=Path(cache_path).parent, suffix=".npz", delete=False
            ) as handle:
                temporary = Path(handle.name)
                np.savez_compressed(
                    handle, values=values, metadata=json.dumps({"key": key, "bulk": bulk})
                )
            os.replace(temporary, cache_path)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
    return result
