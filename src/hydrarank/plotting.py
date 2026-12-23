"""Optional diagnostic plots for hydration-site analyses."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hydrarank.analysis import SiteAnalysis
from hydrarank.entropy import minus_t_delta_s, orientational_entropy, translational_entropy
from hydrarank.exceptions import HydraRankError
from hydrarank.ranking import SiteRanking


def write_analysis_plots(analysis: SiteAnalysis, output_dir: str | Path) -> list[Path]:
    """Write diagnostic plots, including an energy–entropy plot if energies were calculated."""
    plt = _pyplot()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        _plot_occupancy(analysis, output_dir / "site_occupancy.png", plt),
        _plot_residence_distributions(analysis, output_dir / "residence_distributions.png", plt),
        _plot_convergence(analysis, output_dir / "entropy_convergence.png", plt),
    ]
    if analysis.energy is not None:
        paths.append(
            _plot_enthalpy_entropy(
                analysis.rows(),
                analysis.energy.bulk["valid"],
                output_dir / "enthalpy_entropy.png",
                plt,
            )
        )
    return paths


def _plot_enthalpy_entropy(rows, reference_valid, path, plt):
    """Plot the excess pair-energy proxy against the entropy cost for each site."""
    figure, axis = plt.subplots(figsize=(8, 6), dpi=180, layout="constrained")
    axis.set(
        xlabel="Entropy cost, −TΔS (kcal/mol)",
        ylabel="Excess interaction energy, ΔE (kcal/mol)",
        title="Hydration-site enthalpy–entropy balance",
    )
    finite = []
    if reference_valid:
        finite = [
            row
            for row in rows
            if row["delta_e"] is not None
            and row["minus_t_delta_s"] is not None
            and np.isfinite([row["delta_e"], row["minus_t_delta_s"]]).all()
        ]
        if finite:
            x = [row["minus_t_delta_s"] for row in finite]
            y = [row["delta_e"] for row in finite]
            points = axis.scatter(
                x,
                y,
                c=[row["occupancy"] for row in finite],
                cmap="viridis",
                vmin=0,
                vmax=1,
                s=48,
                edgecolors="0.25",
                linewidths=0.5,
                zorder=3,
            )
            figure.colorbar(points, ax=axis, label="Occupancy (fraction of frames)")
            axis.axhline(0, color="0.65", linewidth=0.8)
            axis.axvline(0, color="0.65", linewidth=0.8)
            axis.axline(
                (0, 0), slope=-1, color="0.35", linestyle="--", linewidth=1, label="ΔE − TΔS = 0"
            )
            axis.margins(0.12)
            axis.legend(loc="upper right", fontsize=9)
        else:
            axis.text(
                0.5,
                0.5,
                "No sites with finite energy and entropy estimates",
                transform=axis.transAxes,
                ha="center",
            )
        if len(finite) != len(rows):
            axis.set_title(f"{axis.get_title()}\n{len(rows) - len(finite)} site(s) omitted")
    else:
        axis.text(
            0.5,
            0.5,
            "Bulk reference failed screening; ΔE is undefined",
            transform=axis.transAxes,
            ha="center",
        )
    figure.supxlabel("ΔE is an enthalpy proxy, not a displacement free energy.", fontsize=9)
    if finite:
        _label_energy_sites(axis, finite)
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path


def _label_energy_sites(axis, rows):
    """Place site IDs near their markers while avoiding nearby markers and labels."""
    from matplotlib.text import Text
    from matplotlib.transforms import Bbox

    figure = axis.figure
    figure.canvas.draw()
    figure.set_layout_engine("none")
    renderer = figure.canvas.get_renderer()
    coordinates = [(row["minus_t_delta_s"], row["delta_e"]) for row in rows]
    padding = renderer.points_to_pixels(5)
    occupied = [
        Bbox.from_extents(x - padding, y - padding, x + padding, y + padding)
        for x, y in axis.transData.transform(coordinates)
    ]
    occupied.append(axis.get_legend().get_window_extent(renderer))
    bounds = axis.get_window_extent(renderer)
    directions = [(1, 1), (-1, 1), (1, -1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1)]
    for row, point in zip(rows, coordinates, strict=True):
        annotation = axis.annotate(
            str(row["site"]),
            point,
            xytext=(9, 9),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=8,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.3},
            arrowprops={"arrowstyle": "-", "color": "0.5", "lw": 0.6, "shrinkB": 4},
            zorder=4,
        )
        for offset in ((d * dx, d * dy) for d in (9, 15, 23, 33, 45) for dx, dy in directions):
            annotation.set_position(offset)
            annotation.update_positions(renderer)
            box = Text.get_window_extent(annotation, renderer).expanded(1.15, 1.2)
            if (
                bounds.contains(*box.p0)
                and bounds.contains(*box.p1)
                and not any(box.overlaps(other) for other in occupied)
            ):
                break
        occupied.append(box)


def write_ranking_plot(ranking: SiteRanking, output_dir: str | Path) -> Path:
    """Write a 3D map of site centres coloured by displacement score."""
    plt = _pyplot()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "ranked_site_map.png"
    rows = ranking.rows()
    figure = plt.figure(figsize=(7, 6))
    axis = figure.add_subplot(111, projection="3d")
    if rows:
        xyz = np.array([[row[axis_name] for axis_name in ("x", "y", "z")] for row in rows])
        scores = np.array([row["score"] for row in rows])
        points = axis.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=scores, cmap="viridis", s=55)
        for row, point in zip(rows, xyz, strict=True):
            axis.text(*point, str(row["site"]), fontsize=8)
        label = (
            "deltaE - TdeltaS (kcal/mol)"
            if ranking.mode == "energy"
            else "displacement score (kcal/mol)"
        )
        figure.colorbar(points, ax=axis, label=label, shrink=0.7)
    axis.set(xlabel="x (Å)", ylabel="y (Å)", zlabel="z (Å)", title="Ranked hydration sites")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path


def _plot_occupancy(analysis, path, plt):
    site = np.arange(1, analysis.n_sites + 1)
    figure, axis = plt.subplots(figsize=(max(7, analysis.n_sites * 0.35), 4))
    axis.bar(site, analysis.occupancy)
    axis.set(
        xlabel="site", ylabel="fraction of frames", title="Hydration-site occupancy", ylim=(0, 1)
    )
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path


def _plot_residence_distributions(analysis, path, plt):
    distributions = []
    labels = []
    for index in range(analysis.n_sites):
        members = analysis.sites.labels == index
        lengths = _episode_lengths(
            analysis.observations.frame[members], analysis.observations.water_id[members]
        )
        if lengths:
            distributions.append(np.asarray(lengths) * analysis.observations.dt_ps)
            labels.append(str(index + 1))
    figure, axis = plt.subplots(figsize=(max(7, len(labels) * 0.35), 4))
    if distributions:
        axis.boxplot(distributions, tick_labels=labels, showfliers=False)
    axis.set(xlabel="site", ylabel="episode duration (ps)", title="Residence-time distributions")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path


def _plot_convergence(analysis, path, plt):
    observations = analysis.observations
    checkpoints = np.unique(
        np.linspace(1, observations.n_frames, min(8, observations.n_frames), dtype=int)
    )
    values = np.full((checkpoints.size, analysis.n_sites), np.nan)
    orientations = None
    if observations.n_observations:
        from hydrarank.entropy import water_orientations

        orientations = water_orientations(observations.oxygen, observations.hydrogen)
    for row, stop in enumerate(checkpoints):
        before = observations.frame < stop
        for site in range(analysis.n_sites):
            members = before & (analysis.sites.labels == site)
            s_trans = translational_entropy(observations.oxygen[members])
            s_orient = (
                orientational_entropy(orientations[members]) if orientations is not None else np.nan
            )
            values[row, site] = minus_t_delta_s(s_trans + s_orient, analysis.temperature)
    time_ns = checkpoints * observations.dt_ps / 1000.0
    figure, axis = plt.subplots(figsize=(7, 4))
    for site in range(min(analysis.n_sites, 10)):
        axis.plot(time_ns, values[:, site], marker=".", label=f"site {site + 1}")
    axis.set(xlabel="analysed time (ns)", ylabel="-TΔS (kcal/mol)", title="Entropy convergence")
    if analysis.n_sites:
        axis.legend(fontsize=7, ncol=2)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path


def _episode_lengths(frames: np.ndarray, water_id: np.ndarray) -> list[int]:
    lengths = []
    for identity in np.unique(water_id):
        visits = np.unique(frames[water_id == identity])
        breaks = np.flatnonzero(np.diff(visits) > 1) + 1
        lengths.extend(int(part[-1] - part[0] + 1) for part in np.split(visits, breaks))
    return lengths


def _pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise HydraRankError(
            "plotting requires the optional dependencies; install with 'uv sync --extra plots'"
        ) from None
    return plt
