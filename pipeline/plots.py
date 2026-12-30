"""Figures of the report_* notebooks."""
import colorsys
import warnings
from collections import defaultdict

import contextily as ctx
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from rasterio.windows import from_bounds

from config import AREA_BOUNDS, CORINE_PATHS, DEM_PATH, PROJ_CRS
from pipeline.core import (EARTH_RADIUS_KM, SLOPE_THRESHOLD_DEG, TOPO_MARGIN_DEG, disc_polygons,
                           run_weight_set)

STYLE = {"font.family": ["Calibri", "DejaVu Sans"], "font.size": 24}


def _save_show(fig, save_path):
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.show()


# --- HC-NLDP clusters ----------------------------------------------------------
def _make_palette(n=60):
    phi = 0.618033988749895   # 1/golden ratio
    colours = []
    h = 0.0
    for i in range(n):
        h = (h + phi) % 1.0
        s = 0.70 + 0.15 * (i % 3) / 2
        v = 0.85 + 0.10 * (i % 2)
        colours.append(colorsys.hsv_to_rgb(h, s, v))
    return colours

_GC_PALETTE = _make_palette(60)

def _graph_color_map(labels, nan_sets, noise_mask):
    unique_clusters = sorted(set(labels[~noise_mask].tolist()))
    adj = defaultdict(set)
    for i in range(len(labels)):
        if noise_mask[i]:
            continue
        ci = labels[i]
        for j in nan_sets[i]:
            if not noise_mask[j]:
                cj = labels[j]
                if ci != cj:
                    adj[ci].add(cj)

    N = len(_GC_PALETTE)
    color_idx = {}
    ordered = sorted(unique_clusters, key=lambda c: len(adj[c]), reverse=True)

    for c in ordered:
        neighbor_colors = {color_idx[nb] for nb in adj[c] if nb in color_idx}
        available = [i for i in range(N) if i not in neighbor_colors] or list(range(N))

        if neighbor_colors:
            best = max(available,
                       key=lambda ci: min(abs(ci - nc) for nc in neighbor_colors))
        else:
            best = (len(color_idx) * (N // 7 + 1)) % N
            if best not in available:
                best = available[0]

        color_idx[c] = best

    return color_idx

def _scatter_clusters(ax, X, labels, nan_sets, noise_mask, s=8, alpha=0.6):
    color_idx = _graph_color_map(labels, nan_sets, noise_mask)
    n_colors  = len(set(color_idx.values()))
    for cid, cidx in color_idx.items():
        mask = (labels == cid) & ~noise_mask
        ax.scatter(X[mask, 1], X[mask, 0],
                   c=[_GC_PALETTE[cidx]], s=s, alpha=alpha, zorder=2)
    if noise_mask.any():
        ax.scatter(X[noise_mask, 1], X[noise_mask, 0],
                   c="lightgrey", s=s, alpha=0.35, zorder=1,
                   label=f"Noise / orphans  ({noise_mask.sum()})")
    return n_colors

def _add_bs_and_nldps(ax, X, nldps, noise_mask, bs_topology, nldp_s=220, bs_s=250):
    valid_nldps = [p for p in nldps if not noise_mask[p]]
    ax.scatter(X[valid_nldps, 1], X[valid_nldps, 0],
               marker="*", c="red", s=nldp_s, edgecolors="black",
               linewidths=0.8, label=f"NLDPs  ({len(valid_nldps)})", zorder=4)
    if len(bs_topology) > 0:
        ax.scatter(bs_topology["longitude"], bs_topology["latitude"],
                   marker="^", c="black", s=bs_s, edgecolors="white",
                   linewidths=1.0, label=f"Base stations  ({len(bs_topology)})",
                   zorder=5)

def _finalise_ax(ax, X, bbox, save_path):
    if bbox is not None:
        min_lat, max_lat, min_lon, max_lon = bbox
        ax.set_xlim(min_lon, max_lon)
        ax.set_ylim(min_lat, max_lat)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncol=len(ax.get_legend_handles_labels()[0]), framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.set_aspect(1 / np.cos(np.radians(np.mean(X[:, 0]))), adjustable="box")
    plt.tight_layout()
    _save_show(ax.figure, save_path)

@plt.rc_context(STYLE)
def plot_subclusters(X, sub_labels, nldps, noise_mask, nan_sets, bs_topology,
                     bbox=None, figsize=(14, 10), save_path=None):
    fig, ax = plt.subplots(figsize=figsize)
    _scatter_clusters(ax, X, sub_labels, nan_sets, noise_mask)
    _add_bs_and_nldps(ax, X, nldps, noise_mask, bs_topology)
    _finalise_ax(ax, X, bbox, save_path)

@plt.rc_context(STYLE)
def plot_clusters(X, labels, nldps, noise_mask, nan_sets, bs_topology,
                  bbox=None, figsize=(14, 10), save_path=None):
    fig, ax = plt.subplots(figsize=figsize)
    _scatter_clusters(ax, X, labels, nan_sets, noise_mask)
    _add_bs_and_nldps(ax, X, nldps, noise_mask, bs_topology)
    _finalise_ax(ax, X, bbox, save_path)


# --- terrain and water caution -------------------------------------------------
def _slope_mask_for_bbox(bbox, dem_path, slope_threshold_deg=SLOPE_THRESHOLD_DEG, buffer_deg=0.02):
    """Return (steep_mask, img_extent) for raster overlay inside bbox."""
    from rasterio.windows import from_bounds as _fb
    min_lat, max_lat, min_lon, max_lon = bbox
    with rasterio.open(dem_path) as src:
        window = _fb(min_lon - buffer_deg, min_lat - buffer_deg,
                     max_lon + buffer_deg, max_lat + buffer_deg,
                     src.transform).round_offsets().round_lengths()
        elev_raw = src.read(1, window=window)
        win_tf   = src.window_transform(window)
        nodata   = src.nodata
    elev = elev_raw.astype(np.float64)
    if nodata is not None:
        elev[elev_raw == nodata] = np.nan
    res_deg = abs(win_tf.a)
    mid_lat = (min_lat + max_lat) / 2
    dy_m = res_deg * 111111.0
    dx_m = res_deg * 111111.0 * np.cos(np.radians(mid_lat))
    dz_drow, dz_dcol = np.gradient(elev, dy_m, dx_m)
    slope_grid = np.degrees(np.arctan(np.sqrt(dz_drow**2 + dz_dcol**2)))
    steep_mask = np.where(slope_grid >= slope_threshold_deg, 1.0, np.nan)
    nrows, ncols = slope_grid.shape
    img_extent = [win_tf.c, win_tf.c + ncols * win_tf.a,
                  win_tf.f + nrows * win_tf.e, win_tf.f]
    return steep_mask, img_extent


@plt.rc_context(STYLE)
def plot_terrain(candidates, bs, area, save_path=None, figsize=(16, 14)):
    """Candidates coloured by their caution flag over a street map, with water bodies and steep slope
    shaded. The street map needs an internet connection; without it the rest is still drawn."""
    b = AREA_BOUNDS[area]
    bbox = (b["min_lat"], b["max_lat"], b["min_lon"], b["max_lon"])
    min_lat, max_lat, min_lon, max_lon = bbox
    corine = gpd.read_file(CORINE_PATHS[area])
    water = corine[corine["Code_18"].str[:1].isin(["4", "5"])].to_crs("EPSG:4326")
    steep_mask, img_extent = _slope_mask_for_bbox(bbox, DEM_PATH)

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(min_lon, max_lon)
    ax.set_ylim(min_lat, max_lat)
    try:
        ctx.add_basemap(ax, crs="EPSG:4326", source=ctx.providers.Esri.WorldStreetMap,
                        attribution_size=7, zoom="auto")
    except Exception as error:
        warnings.warn(f"Street map not loaded ({type(error).__name__}).")
    ax.imshow(steep_mask, extent=img_extent, origin="upper",
              cmap=ListedColormap(["saddlebrown"]), alpha=0.40, zorder=3)
    water = water.cx[min_lon:max_lon, min_lat:max_lat]
    if len(water):
        water.plot(ax=ax, color="blue", alpha=0.40, edgecolor="darkblue", linewidth=0.6, zorder=4)

    ax.scatter(bs["longitude"], bs["latitude"], marker="^", c="black", s=340, edgecolors="white",
               linewidths=1.0, label=f"Base stations  ({len(bs)})", zorder=6)
    for flag, colour, label in (("valid", "red", "Candidate"), ("slope", "saddlebrown", "Caution: steep slope"),
                                ("water", "blue", "Caution: water")):
        group = candidates[candidates["flag"] == flag]
        if len(group):
            ax.scatter(group["longitude"], group["latitude"], marker="*", c=colour, s=290 if len(candidates) < 2000 else 12,
                       edgecolors="black" if len(candidates) < 2000 else "none", linewidths=0.6,
                       label=f"{label}  ({len(group)})", zorder=7)
    patches = [Patch(facecolor="blue", alpha=0.40, label="Water bodies (CORINE)"),
               Patch(facecolor="saddlebrown", alpha=0.40, label=f"Slope >= {SLOPE_THRESHOLD_DEG:g} deg (DEM)")]
    handles, _ = ax.get_legend_handles_labels()
    legend = ax.legend(handles=handles + patches, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    for handle in legend.legend_handles[:len(handles)]:
        handle.set_sizes([290])   # readable even when the map markers are small
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect(1 / np.cos(np.radians((min_lat + max_lat) / 2)), adjustable="box")
    _save_show(fig, save_path)


# --- weight-set sweep ----------------------------------------------------------
DASH_PERIOD = 9  # (on=6, off=3) px pattern, phase-shifted per line so coincident lines interleave
                  # rather than one hiding the other entirely.

# (column, colour, marker, legend name, kind), all on one y-axis; the lines are drawn on top of the Psi bars.
PLOT_METRICS = [
    ("r_P1", "tab:green", "D", "P1 (% above min)", "line"),
    ("r_P2", "tab:orange", "^", "P2 (% above min)", "line"),
    ("psi_pp", "tab:purple", None, "Ψ (pp)", "bar"),
]
Y_LABEL = "Change from minimum (%) / Ψ (pp)"
BAR_WIDTH_FRACTION = {"psi_pp": 0.25}   # of the w2 spacing
BAR_ALPHA = {"psi_pp": 0.85}


def y_upper(area, sweep_df):
    """Upper y-limit: the largest plotted value in this scenario plus a 10% buffer."""
    vmax = max(np.nanmax(sweep_df[m].to_numpy(dtype=float)) for m, *_ in PLOT_METRICS)
    return vmax * 1.1 if vmax > 0 else 1.0


@plt.rc_context({**STYLE, "font.size": 30})
def plot_sweep(area, sweep_df, save_path, mark_balanced=True):
    """`sweep_df` must hold every PLOT_METRICS column (i.e. the balanced-set scored table). r_P1 and r_P2 are
    dashed lines and Psi (= psi_pp) purple bars on one y-axis from 0 to the scenario max + 10%. With
    `mark_balanced`, a star just under the top of the Psi bar marks every weight set tied at the minimum Psi."""
    x = sweep_df["w2"].to_numpy(dtype=float)  # numeric x-axis: the weight that varies across the sweep
    gap = np.diff(np.sort(x)).min() if len(x) > 1 else 0.1
    n_lines = sum(kind == "line" for *_, kind in PLOT_METRICS)

    fig, ax_base = plt.subplots(figsize=(26, 12))
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.14, top=0.76)

    w1_values = sweep_df["w1"].unique()
    if len(w1_values) == 1:  # w1 fixed -> w3 is determined by w2
        w1 = w1_values[0]
        ax_base.set_xlabel("w2")
    else:
        ax_base.set_xlabel("w2 (M2 weight)")
    ax_base.set_xticks(x)
    ax_base.set_xticklabels([f"{v:.2f}" for v in x])
    ax_base.set_xlim(x.min() - gap / 2, x.max() + gap / 2)

    ax_top = ax_base.twiny()
    ax_top.set_xlim(ax_base.get_xlim())
    ax_top.set_xticks(x)
    ax_top.set_xticklabels(sweep_df["n_selected"])
    ax_top.set_xlabel("Number of Selected BSs", labelpad=14)

    handles = []
    i_line = 0
    for metric, color, marker, name, kind in PLOT_METRICS:
        if kind == "line":
            # All lines dashed, each with its own phase offset -- when two metrics are numerically
            # coincident (as happens in Area B), their dashes interleave instead of one line fully
            # masking the other. Markers are unfilled and sized per line for the same reason: stacked
            # rings stay visible where a stack of filled markers would not.
            phase = i_line * (DASH_PERIOD / n_lines)
            (handle,) = ax_base.plot(
                x, sweep_df[metric], color=color, marker=marker,
                linestyle=(phase, (6, 3)), linewidth=1.8,
                markersize=20 - 2.0 * i_line, markerfacecolor="none", markeredgewidth=2,
                zorder=3, label=name,  # above the Psi bars
            )
            i_line += 1
        else:
            handle = ax_base.bar(
                x, sweep_df[metric], width=BAR_WIDTH_FRACTION[metric] * gap,
                color=color, alpha=BAR_ALPHA[metric], zorder=1, label=name,
            )
        handles.append(handle)

    ax_base.set_ylim(0, y_upper(area, sweep_df))
    ax_base.set_ylabel(Y_LABEL, labelpad=10)

    if mark_balanced:
        # Every weight set tied at the minimum Psi (same rounding as choose_balanced).
        psi = sweep_df["psi_pp"].round(12)
        tied = sweep_df.loc[psi == psi.min()]
        # Star just under the top edge of each tied Psi bar, or just above it when the bar is too
        # short to hold the star (e.g. Psi = 0). Offsets are in points, so they are the same
        # whatever the axis range; the axes position and limits are final at this point.
        def bar_height_pt(value):
            y0, y1 = ax_base.transData.transform([(0, 0), (0, value)])[:, 1]
            return (y1 - y0) * 72 / fig.dpi

        star_name = f"Balanced set ({', '.join(tied['weight_set'])})"
        for j, (_, r) in enumerate(tied.iterrows()):
            dy = -10 if bar_height_pt(r["psi_pp"]) >= 20 else 10
            (mark,) = ax_base.plot(
                r["w2"], r["psi_pp"], linestyle="none", marker="*", markersize=30,
                markerfacecolor="gold", markeredgecolor="black", markeredgewidth=1.0, zorder=10,
                transform=transforms.offset_copy(ax_base.transData, fig=fig, y=dy, units="points"),
                clip_on=False, label=star_name if j == 0 else "_nolegend_",
            )
            if j == 0:
                handles.append(mark)

    # Legend at the top of the figure, above the "Number of Selected BSs" axis.
    fig.legend(
        handles, [h.get_label() for h in handles],
        loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=len(handles),
    )

    # Tight bounding box with a small border: the saved PNG keeps almost no white space around the
    # axes, labels and legend (Area A and B can differ slightly in pixel size).
    fig.savefig(save_path, dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.show()


# --- candidate map -------------------------------------------------------------
# Okabe-Ito colour-blind-safe colours
HATA_CANDIDATE_COLOR = {"Urban": "#D55E00", "Suburban": "#009E73", "Rural": "#E69F00"}
WEAK_COVERED_COLOR = "#2a78d6"
WEAK_UNCOVERED_COLOR = "#bdbdbd"


@plt.rc_context({**STYLE, "font.size": 30})
def plot_selection_map(state, topology_a, settings, w1, w2, w3, save_path=None, anonymise=False):
    """Map the selection of weights (w1, w2, w3): weak bins split into covered / not covered, existing
    BSs, selected candidates and their r_OH coverage discs, labelled with the selection order.

    With anonymise=True the map carries no coordinates, so it can be shown without revealing the site
    locations: it shows the coverage area with an equal margin wide enough for every selected disc."""
    area = state["area"]
    result = run_weight_set(state, w1, w2, w3, settings.overlap_allowance, settings.n_select)
    selected_idx = result["selected_idx"]

    candidates = state["candidates"]
    weak = state["weak"]
    covered = result["union_mask"]  # boolean mask over the area's weak bins (see greedy_select)

    # Coverage discs D(c) of radius r_OH, built in PROJ_CRS exactly as in the overlap constraint,
    # then reprojected to EPSG:4326 for plotting alongside lat/lon data.
    circles = gpd.GeoSeries(
        disc_polygons(state["xy_m"][selected_idx], state["r_oh"][selected_idx]), crs=PROJ_CRS
    ).to_crs("EPSG:4326")

    fig, ax = plt.subplots(figsize=(20, 15))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.08, top=0.90)

    ax.scatter(weak.loc[~covered, "longitude"], weak.loc[~covered, "latitude"], s=3,
               color=WEAK_UNCOVERED_COLOR, alpha=0.5, zorder=1)
    ax.scatter(weak.loc[covered, "longitude"], weak.loc[covered, "latitude"], s=3,
               color=WEAK_COVERED_COLOR, alpha=0.5, zorder=1)
    # Existing BSs of the extended topology box: filled inside the area, hollow outside it.
    inside = topology_a["in_area"].to_numpy(dtype=bool)
    ax.scatter(
        topology_a.loc[inside, "longitude"], topology_a.loc[inside, "latitude"], marker="^", color="black",
        s=200, edgecolor="white", linewidth=0.4, label="Existing BS", zorder=2,
    )
    ax.scatter(
        topology_a.loc[~inside, "longitude"], topology_a.loc[~inside, "latitude"], marker="^",
        facecolor="white", edgecolor="black", s=200, linewidth=1.0, label="Existing BS outside the area", zorder=2,
    )
    # Coverage area: the weak bins (and so every footprint) come from inside this box only.
    b = AREA_BOUNDS[area]
    ax.add_patch(plt.Rectangle(
        (b["min_lon"], b["min_lat"]), b["max_lon"] - b["min_lon"], b["max_lat"] - b["min_lat"],
        fill=False, edgecolor="black", linestyle=(0, (6, 4)), linewidth=1.4, label="Coverage area", zorder=2,
    ))

    for order, (idx, geom) in enumerate(zip(selected_idx, circles), start=1):
        row = candidates.iloc[idx]
        color = HATA_CANDIDATE_COLOR[row["hata_class"]]

        gpd.GeoSeries([geom], crs="EPSG:4326").boundary.plot(
            ax=ax, color=color, linestyle="--", linewidth=1.8, zorder=3
        )
        ax.scatter(
            row["longitude"], row["latitude"], color=color, edgecolor="black",
            linewidth=0.8, marker="o", s=240, zorder=4,
        )
        ax.annotate(
            f"#{order}",
            (row["longitude"], row["latitude"]),
            textcoords="offset points", xytext=(0, 8),
            ha="center", fontsize=20, fontweight="bold", color="black", zorder=5,
        )

    # Correct on-screen aspect for lat/lon degrees (1 deg longitude != 1 deg latitude in km).
    mean_lat = candidates["latitude"].mean()
    # Zoom to the extended topology box (coverage box +/- TOPO_MARGIN_DEG), so the
    # BSs just outside the area are visible; coverage discs reaching beyond it are clipped at the axes.
    # adjustable="box": the limits are kept exactly and the frame is resized to keep the km aspect.
    if anonymise:
        # Coverage area extended by the same margin on every side: the largest distance (km) by which a
        # selected coverage disc reaches beyond the area, plus a 2 % pad so no disc touches the frame.
        # BSs and bins outside the view are clipped.
        MAP_PAD_FRACTION = 0.02
        b = AREA_BOUNDS[area]
        c_lon_min, c_lat_min, c_lon_max, c_lat_max = circles.total_bounds
        km_per_deg_lat = EARTH_RADIUS_KM * np.pi / 180
        km_per_deg_lon = km_per_deg_lat * np.cos(np.radians(mean_lat))
        protrusion_km = max(0.0,
                            (b["min_lon"] - c_lon_min) * km_per_deg_lon, (c_lon_max - b["max_lon"]) * km_per_deg_lon,
                            (b["min_lat"] - c_lat_min) * km_per_deg_lat, (c_lat_max - b["max_lat"]) * km_per_deg_lat)
        pad_lon = protrusion_km / km_per_deg_lon + (b["max_lon"] - b["min_lon"]) * MAP_PAD_FRACTION
        pad_lat = protrusion_km / km_per_deg_lat + (b["max_lat"] - b["min_lat"]) * MAP_PAD_FRACTION
        ax.set_xlim(b["min_lon"] - pad_lon, b["max_lon"] + pad_lon)
        ax.set_ylim(b["min_lat"] - pad_lat, b["max_lat"] + pad_lat)
    else:
        b = AREA_BOUNDS[area]
        ax.set_xlim(b["min_lon"] - TOPO_MARGIN_DEG, b["max_lon"] + TOPO_MARGIN_DEG)
        ax.set_ylim(b["min_lat"] - TOPO_MARGIN_DEG, b["max_lat"] + TOPO_MARGIN_DEG)
    # Top edge of the map = the higher of the most extended selected disc and the coverage area (+0.5 % of the
    # height); the other sides are unchanged.
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, max(circles.total_bounds[3], AREA_BOUNDS[area]["max_lat"]) + 0.005 * (hi - lo))
    ax.set_aspect(1 / np.cos(np.radians(mean_lat)), adjustable="box")

    if anonymise:   # site locations are confidential: no coordinates on the axes, and no axes frame
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    else:
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
    hata_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markeredgecolor="black",
                   markersize=18, label=hc)
        for hc, c in HATA_CANDIDATE_COLOR.items()
    ]
    base_handles, _ = ax.get_legend_handles_labels()
    # Single-row legend above the map, outside the axes, so it never hides weak bins / candidates.
    leg = ax.legend(handles=base_handles + hata_handles, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), ncol=len(base_handles + hata_handles), frameon=True, borderaxespad=0.3,
              handlelength=1.0, handletextpad=0.3, columnspacing=1.2)
    # Resize the map so its width equals the legend's width (km aspect kept, so the height grows with it).
    fig.canvas.draw()
    _leg = leg.get_window_extent().transformed(fig.transFigure.inverted())
    _ax = ax.get_position()
    ax.set_position([_leg.x0, _ax.y0, _leg.width, _ax.height * _leg.width / _ax.width])


    if save_path:
        # Tight bounding box with a small border: almost no white space around map and legend.
        fig.savefig(save_path, dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.show()
