"""The pipeline: weak bins -> screening -> MCCF ranking and selection -> balanced weight set."""
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from pyproj import Transformer
from rasterio.windows import from_bounds
from rasterio.windows import transform as window_transform
from sklearn.neighbors import BallTree

from config import AREA_BOUNDS, CORINE_PATHS, COVERAGE_CSV, DEM_PATH, PROJ_CRS, TOPOLOGY_CSV

RSRP_WEAK_THRESHOLD_DBM = -100.0   # weak bin: RSRP below this
EARTH_RADIUS_KM = 6371.0           # every haversine distance (clustering, footprints, M2)
DISC_QUAD_SEGS = 64                # polygon vertices per quarter circle of a coverage disc
TOPO_MARGIN_DEG = 0.06             # existing BSs this far outside an area count as neighbours too

# Candidate screening
BUFFER_RADIUS_KM = 1.0             # water candidates take the majority land class within this buffer
SLOPE_THRESHOLD_DEG = 20.0         # caution flag for slope >= this
SLOPE_DEM_BUFFER_DEG = 0.05        # DEM window margin around the candidates for the slope grid
DEM_PRELOAD_MARGIN_DEG = SLOPE_DEM_BUFFER_DEG + 0.01

# MCCF ranking weights (w1, w2, w3), w1 fixed at 0.6
WEIGHT_SETS = [(0.60, round(0.05 * i, 2), round(0.40 - 0.05 * i, 2)) for i in range(1, 8)]

# Balanced weight set: relative-change criterion on these metrics (+1 = maximise)
BALANCE_OBJECTIVES = {"P1": +1, "P2": +1}
OBJECTIVE_RTOL = 1e-9


# --- data ----------------------------------------------------------------------
def bound_by_area(df, area, lat_col="latitude", lon_col="longitude"):
    """Restrict df to the geographic bounding box of `area`."""
    b = AREA_BOUNDS[area]
    lon = df[lon_col]
    lon_mask = (lon <= b["max_lon"]) if b["max_lon_inclusive"] else (lon < b["max_lon"])
    mask = (
        (df[lat_col] >= b["min_lat"]) & (df[lat_col] <= b["max_lat"])
        & (lon >= b["min_lon"]) & lon_mask
    )
    return df.loc[mask].reset_index(drop=True)


def weak_bins(coverage, area, min_count_samples, min_count_distincts):
    """Weak bins W of `area` (eq. 3.1), with enough samples and distinct users."""
    cov = bound_by_area(coverage, area)
    return cov.loc[
        (cov["rsrp"] < RSRP_WEAK_THRESHOLD_DBM)
        & (cov["count_samples"] >= min_count_samples)
        & (cov["count_distincts"] >= min_count_distincts)
    ].reset_index(drop=True)


def gamma_bounds(coverage, area):
    """Range of log(1 + count_samples) over the unfiltered (F0) weak bins, used to scale the footprint
    confidence so that it is comparable across bin filters."""
    gamma = np.log1p(weak_bins(coverage, area, 1, 1)["count_samples"].to_numpy())
    return gamma.min(), gamma.max()


def extended_bs_table(topology_all, area):
    """Existing BSs inside `area` or within TOPO_MARGIN_DEG of it, so that a BS just outside the area
    still counts as a neighbour. Returns the table and d_avg, the mean distance (km) from each BS
    inside the area to its nearest BS in the table (the HC-NLDP diameter cap)."""
    b = AREA_BOUNDS[area]
    m = TOPO_MARGIN_DEG
    lat, lon = topology_all["latitude"], topology_all["longitude"]
    near = (lat.between(round(b["min_lat"] - m, 6), round(b["max_lat"] + m, 6))
            & lon.between(round(b["min_lon"] - m, 6), round(b["max_lon"] + m, 6)))
    ext = topology_all.loc[near].reset_index(drop=True)
    lon = ext["longitude"]
    in_area = (ext["latitude"].between(b["min_lat"], b["max_lat"]) & (lon >= b["min_lon"])
               & ((lon <= b["max_lon"]) if b["max_lon_inclusive"] else (lon < b["max_lon"])))
    coords = np.radians(ext[["latitude", "longitude"]].to_numpy())
    dist, _ = BallTree(coords, metric="haversine").query(coords, k=2)   # column 0 is the BS itself
    ext["in_area"] = in_area
    return ext, float((dist[:, 1] * EARTH_RADIUS_KM)[in_area.to_numpy()].mean())


def read_dem_area(area):
    b = AREA_BOUNDS[area]
    m = DEM_PRELOAD_MARGIN_DEG
    with rasterio.open(DEM_PATH) as src:
        win = from_bounds(b["min_lon"] - m, b["min_lat"] - m, b["max_lon"] + m, b["max_lat"] + m,
                          src.transform).round_offsets().round_lengths()
        return dict(elev=src.read(1, window=win), row_off=int(win.row_off), col_off=int(win.col_off),
                    transform=src.transform, nodata=src.nodata)


# --- geometry ------------------------------------------------------------------
def to_radians_xy(df, lat_col="latitude", lon_col="longitude"):
    return np.radians(df[[lat_col, lon_col]].to_numpy())


def build_balltree(df, lat_col="latitude", lon_col="longitude"):
    """Build a haversine BallTree once; the caller keeps the radian coords for reuse."""
    coords_rad = to_radians_xy(df, lat_col, lon_col)
    tree = BallTree(coords_rad, metric="haversine")
    return tree, coords_rad


def nearest_distance_km(query_coords_rad, tree):
    dist_rad, _ = tree.query(query_coords_rad, k=1)
    return dist_rad[:, 0] * EARTH_RADIUS_KM


def compute_footprints(candidate_coords_rad, radius_km, weak_tree):
    """Footprint bin set F(c) (eq. 3.6): positional indices into W within each candidate's r_OH."""
    radii_rad = np.asarray(radius_km, dtype=float) / EARTH_RADIUS_KM
    return weak_tree.query_radius(candidate_coords_rad, r=radii_rad)


def minmax_normalize(values, name=""):
    """Min-max scale to [0, 1] (eq. 3.18). Degenerate max==min returns 0.5 for all, with a warning."""
    values = np.asarray(values, dtype=float)
    vmin, vmax = values.min(), values.max()
    if np.isclose(vmax, vmin):
        warnings.warn(
            f"Degenerate range for {name}: max == min == {vmax}; returning 0.5 for every candidate."
        )
        return np.full_like(values, 0.5)
    return (values - vmin) / (vmax - vmin)


TO_PROJ = Transformer.from_crs("EPSG:4326", PROJ_CRS, always_xy=True)


def project_xy_m(df, lat_col="latitude", lon_col="longitude"):
    """Planar (x, y) in metres in PROJ_CRS -- used only to build coverage-disc polygons."""
    x, y = TO_PROJ.transform(df[lon_col].to_numpy(), df[lat_col].to_numpy())
    return np.column_stack([x, y])


def disc_polygons(xy_m, radius_km):
    """Coverage disc(s) D(c) (eq. 3.5) as polygons in PROJ_CRS."""
    return shapely.buffer(
        shapely.points(xy_m), np.asarray(radius_km, dtype=float) * 1000, quad_segs=DISC_QUAD_SEGS
    )


def lens_area(r1, r2, d):
    """Exact intersection area of two circles with radii r1, r2 and centre distance d (vectorised).
    Used only as a cheap pre-check in `admissible`."""
    r1, r2, d = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (r1, r2, d)))
    area = np.zeros(d.shape)
    contained = d <= np.abs(r1 - r2)
    area[contained] = np.pi * np.minimum(r1, r2)[contained] ** 2
    partial = (d < r1 + r2) & ~contained
    a, b, dd = r1[partial], r2[partial], d[partial]
    ang_a = np.arccos(np.clip((dd**2 + a**2 - b**2) / (2 * dd * a), -1.0, 1.0))
    ang_b = np.arccos(np.clip((dd**2 + b**2 - a**2) / (2 * dd * b), -1.0, 1.0))
    kite = np.sqrt(np.clip((-dd + a + b) * (dd + a - b) * (dd - a + b) * (dd + a + b), 0.0, None))
    area[partial] = a**2 * ang_a + b**2 * ang_b - 0.5 * kite
    return area


# --- candidate screening -------------------------------------------------------
def corine_to_hata(code):
    """CORINE Level-3 code -> Hata category."""
    code = str(code)
    if code in {"111"}:
        return "Urban"
    if code in {"112", "121", "122", "123", "124", "131", "132", "133", "141", "142"}:
        return "Suburban"
    if code[:1] in {"2", "3"}:
        return "Rural"
    if code[:1] in {"4", "5"}:
        return "Water"
    return "Unknown"


LAND_CLASSES = ["Urban", "Suburban", "Rural"]


def assign_hata(candidates_gdf, clutter_gdf):
    """Spatial-join candidate points to the clutter polygon they fall within, falling back to
    the nearest polygon for boundary gaps."""
    joined = gpd.sjoin(candidates_gdf, clutter_gdf[["hata", "geometry"]], how="left", predicate="within")
    joined = joined[~joined.index.duplicated(keep="first")]

    missing = joined["hata"].isna()
    if missing.any():
        nearest = gpd.sjoin_nearest(
            candidates_gdf.loc[missing].to_crs(PROJ_CRS),
            clutter_gdf[["hata", "geometry"]].to_crs(PROJ_CRS),
            how="left",
        )
        joined.loc[missing, "hata"] = nearest["hata"].values

    return joined["hata"]


def steep_slope_mask(lats, lons, dem_area):
    """True where the SRTM-derived slope at (lat, lon) is >= SLOPE_THRESHOLD_DEG. (np.gradient over a DEM window = candidate bbox +/- SLOPE_DEM_BUFFER_DEG,
    nearest-pixel lookup), vectorised; the window is cut from the elevation preloaded in `dem`."""
    lats, lons = np.asarray(lats, dtype=float), np.asarray(lons, dtype=float)
    buf = SLOPE_DEM_BUFFER_DEG
    window = from_bounds(
        lons.min() - buf, lats.min() - buf, lons.max() + buf, lats.max() + buf, dem_area["transform"],
    ).round_offsets().round_lengths()
    r0, c0 = int(window.row_off) - dem_area["row_off"], int(window.col_off) - dem_area["col_off"]
    h, w = int(window.height), int(window.width)
    if r0 < 0 or c0 < 0 or r0 + h > dem_area["elev"].shape[0] or c0 + w > dem_area["elev"].shape[1]:
        raise ValueError("Slope window extends beyond the preloaded DEM; increase DEM_PRELOAD_MARGIN_DEG.")
    elev_raw = dem_area["elev"][r0:r0 + h, c0:c0 + w]
    win_tf = window_transform(window, dem_area["transform"])
    nodata = dem_area["nodata"]

    elev = elev_raw.astype(np.float64)
    if nodata is not None:
        elev[elev_raw == nodata] = np.nan
    res_deg = abs(win_tf.a)
    dy_m = res_deg * 111111.0
    dx_m = res_deg * 111111.0 * np.cos(np.radians(lats.mean()))
    dz_drow, dz_dcol = np.gradient(elev, dy_m, dx_m)
    slope_grid = np.degrees(np.arctan(np.sqrt(dz_drow**2 + dz_dcol**2)))
    rows = np.clip(np.rint((lats - win_tf.f) / win_tf.e).astype(int), 0, slope_grid.shape[0] - 1)
    cols = np.clip(np.rint((lons - win_tf.c) / win_tf.a).astype(int), 0, slope_grid.shape[1] - 1)
    s = slope_grid[rows, cols]
    return ~np.isnan(s) & (s >= SLOPE_THRESHOLD_DEG)


def majority_land_hata_in_buffer(point_m, clutter_m, radius_km=BUFFER_RADIUS_KM):
    """Area-weighted majority land-based Hata class within a radius_km buffer of point_m
    (metric CRS). Returns None if no land-based clutter is found within the buffer."""
    buffer_geom = point_m.buffer(radius_km * 1000)
    clipped = clutter_m.clip(buffer_geom)
    clipped = clipped[clipped["hata"].isin(LAND_CLASSES)]
    if clipped.empty:
        return None
    area_by_class = clipped.geometry.area.groupby(clipped["hata"]).sum()
    return area_by_class.idxmax()


def screen_candidates(area, points, corine, dem_area, log):
    """Steps 1-3 of the markdown above. `points` has s2id20 / latitude / longitude columns.
    Returns the candidate pool with hata_class and flag, in the order of `points`."""
    raw = points[["s2id20", "latitude", "longitude"]].reset_index(drop=True)

    clutter = corine.copy()
    clutter["hata"] = clutter["Code_18"].map(corine_to_hata)
    raw_gdf = gpd.GeoDataFrame(
        raw, geometry=gpd.points_from_xy(raw["longitude"], raw["latitude"]), crs="EPSG:4326",
    )
    raw_gdf["hata_class"] = assign_hata(raw_gdf, clutter).values

    water_mask = (raw_gdf["hata_class"] == "Water").to_numpy()
    slope_mask = steep_slope_mask(raw_gdf["latitude"], raw_gdf["longitude"], dem_area)
    raw_gdf["flag"] = np.select([water_mask, slope_mask], ["water", "slope"], default="valid")

    n_water = int(water_mask.sum())
    if n_water:
        clutter_m = clutter.to_crs(PROJ_CRS)
        raw_m_geom = raw_gdf.to_crs(PROJ_CRS).geometry
        resolved = [majority_land_hata_in_buffer(raw_m_geom.iloc[i], clutter_m)
                    for i in np.flatnonzero(water_mask)]
        raw_gdf.loc[water_mask, "hata_class"] = resolved

    valid_mask = raw_gdf["hata_class"].isin(LAND_CLASSES).to_numpy()
    n_dropped = int((~valid_mask).sum())
    if n_dropped:
        warnings.warn(f"Area {area}: {n_dropped} candidate(s) without a land class within "
                      f"{BUFFER_RADIUS_KM} km (or Unknown CORINE class) dropped.")
    candidates = raw_gdf.loc[valid_mask, ["s2id20", "latitude", "longitude", "hata_class", "flag"]]
    candidates = pd.DataFrame(candidates).reset_index(drop=True)

    log.append(
        f"Area {area}: {len(points)} candidate points ({n_water} on water, resolved via {BUFFER_RADIUS_KM:.0f} km buffer)  "
        f"-{n_dropped} unresolved  -> {len(candidates)} screened candidates; "
        f"flags {candidates['flag'].value_counts().to_dict()}"
    )
    return candidates


# --- MCCF ranking, selection and metrics ---------------------------------------
def build_area_state(area, weak, candidates_a, topology_a, gamma_range, settings, log):
    """Steps 2-6: everything that depends only on the candidate pool of `area`, computed once.
    Returns None when no candidate passes the M2 filter, so the caller can skip the area."""
    weak_tree, _ = build_balltree(weak)
    topo_tree, _ = build_balltree(topology_a)

    # Step 2: per-candidate Hata radius r_OH
    r_oh = candidates_a["hata_class"].map(settings.hata_radius_km).to_numpy(dtype=float)

    # Step 3: footprints F(c) (eq. 3.6)
    cand_coords_rad = to_radians_xy(candidates_a)
    footprints = compute_footprints(cand_coords_rad, r_oh, weak_tree)

    # Step 6: drop empty-footprint candidates from the pool
    footprint_sizes = np.array([len(ix) for ix in footprints])
    empty_mask = footprint_sizes == 0
    n_empty = int(empty_mask.sum())
    log.append(f"Area {area}: {n_empty} of {len(candidates_a)} candidates have an empty footprint "
               "and are excluded from the pool P.")

    kept = candidates_a.loc[~empty_mask].reset_index(drop=True)
    kept_footprints = [footprints[i] for i in np.flatnonzero(~empty_mask)]
    kept_r_oh = r_oh[~empty_mask]
    kept_coords_rad = cand_coords_rad[~empty_mask]
    kept_xy_m = project_xy_m(kept)  # disc centres for the area-based overlap (eq. 3.20)

    # Step 4: ranking metrics M1-M4
    M1 = np.array([len(ix) for ix in kept_footprints], dtype=float)              # eq. 3.7
    nn_dist_km = nearest_distance_km(kept_coords_rad, topo_tree)
    M2 = nn_dist_km / kept_r_oh                                                  # eq. 3.8
    weak_rsrp = weak["rsrp"].to_numpy()
    M3 = np.array([weak_rsrp[ix].mean() for ix in kept_footprints])              # eq. 3.9
    M4 = M1 / len(weak) * 100                                                    # eq. 3.10

    screened = kept.assign(r_oh_km=kept_r_oh, M1=M1, M2=M2, M3=M3, M4=M4, in_pool=M2 >= settings.m2_thres)

    # Drop candidates whose separation ratio is below M2_THRES, before normalisation.
    m2_mask = M2 >= settings.m2_thres
    n_low_m2 = int((~m2_mask).sum())
    log.append(f"Area {area}: {n_low_m2} of {len(kept)} candidates have M2 < {settings.m2_thres} "
               "and are excluded from the pool P.")
    if not m2_mask.any():
        log.append(f"Area {area}: no candidate has M2 >= {settings.m2_thres}; the pool P is empty, area skipped.")
        return None
    kept = kept.loc[m2_mask].reset_index(drop=True)
    kept_footprints = [kept_footprints[i] for i in np.flatnonzero(m2_mask)]
    kept_r_oh = kept_r_oh[m2_mask]
    kept_xy_m = kept_xy_m[m2_mask]
    M1, M2, M3, M4 = M1[m2_mask], M2[m2_mask], M3[m2_mask], M4[m2_mask]

    # Step 5: min-max normalisation over the pool P, M3 inverted
    M1n = minmax_normalize(M1, f"Area {area} M1")
    M2n = minmax_normalize(M2, f"Area {area} M2")
    M3n = 1.0 - minmax_normalize(M3, f"Area {area} M3")

    # Reporting-metric ingredients, also pool-wide and independent of weights (eq. 3.11-3.12)
    gamma = np.log1p(weak["count_samples"].to_numpy())
    gamma_hat = (gamma - gamma_range[0]) / (gamma_range[1] - gamma_range[0])
    count_distincts = weak["count_distincts"].to_numpy()

    return {
        "area": area,
        "candidates": kept,
        "screened": screened,
        "footprints": kept_footprints,
        "r_oh": kept_r_oh,
        "xy_m": kept_xy_m,
        "weak": weak,
        "weak_rsrp": weak_rsrp,
        "M1": M1, "M2": M2, "M3": M3, "M4": M4,
        "M1n": M1n, "M2n": M2n, "M3n": M3n,
        "gamma_hat": gamma_hat,
        "count_distincts": count_distincts,
        "n_empty_footprint": n_empty,
        "n_low_m2": n_low_m2,
    }


def admissible(c, selected, sel_discs, xy_m, r_oh_km, overlap_allowance):
    """Indicator of eq. (3.22) for admitting candidate c to the current selection. With
    S' = selected + {c}, c is rejected if any member d of S' has an overlap fraction phi_ovl(d, S')
    (eq. 3.20) above alpha_ovl (eq. 3.21). Only c and the members whose discs intersect D(c) are
    evaluated. Disc areas are planar, in PROJ_CRS."""
    sel = np.asarray(selected)
    radius_m = np.asarray(r_oh_km, dtype=float) * 1000
    sel_xy, sel_r = xy_m[sel], radius_m[sel]

    dist_c = np.hypot(*(sel_xy - xy_m[c]).T)
    touching = np.flatnonzero(dist_c < sel_r + radius_m[c])
    if touching.size == 0:
        return True  # D(c) is disjoint from every selected disc

    # Pre-check: a single pairwise lens already above alpha_ovl rules c out.
    lens = lens_area(radius_m[c], sel_r[touching], dist_c[touching])
    if (lens / (np.pi * radius_m[c] ** 2)).max() > overlap_allowance:
        return False
    if (lens / (np.pi * sel_r[touching] ** 2)).max() > overlap_allowance:
        return False

    # phi_ovl(c, S')
    disc_c = disc_polygons(xy_m[c], r_oh_km[c])
    others = shapely.union_all([sel_discs[k] for k in touching])
    if shapely.area(shapely.intersection(disc_c, others)) / shapely.area(disc_c) > overlap_allowance:
        return False

    # phi_ovl(d, S') for every selected member d whose disc intersects D(c)
    for k in touching:
        dist_k = np.hypot(*(sel_xy - sel_xy[k]).T)
        nbrs = np.flatnonzero(dist_k < sel_r + sel_r[k])
        others = shapely.union_all([disc_c] + [sel_discs[j] for j in nbrs if j != k])
        disc_k = sel_discs[k]
        if shapely.area(shapely.intersection(disc_k, others)) / shapely.area(disc_k) > overlap_allowance:
            return False
    return True


def greedy_select(order, footprints, xy_m, r_oh_km, n_select, overlap_allowance, n_weak):
    """Greedy overlap-constrained selection (Section 3.8.2). `order` is the candidate indices sorted
    by descending composite score. Admission is decided on disc area (`admissible`); the incremental
    footprints (eq. 3.24) and the union footprint (eq. 3.23, a Boolean mask over the |W| weak bins)
    are on weak bins, for the performance metrics."""
    selected, sel_discs, incremental_footprints = [], [], []
    union_mask = np.zeros(n_weak, dtype=bool)
    for idx in order:
        if len(selected) >= n_select:
            break
        if selected and not admissible(idx, selected, sel_discs, xy_m, r_oh_km, overlap_allowance):
            continue
        F = footprints[idx]
        incremental_footprints.append(F[~union_mask[F]])      # eq. 3.24
        union_mask[F] = True
        selected.append(idx)
        sel_discs.append(disc_polygons(xy_m[idx], r_oh_km[idx]))
    return selected, incremental_footprints, union_mask


def run_weight_set(state, w1, w2, w3, overlap_allowance, n_select):
    """Steps 7-10 for one weight set: composite score, selection, and performance metrics."""
    S = w1 * state["M1n"] + w2 * state["M2n"] + w3 * state["M3n"]      # eq. 3.19

    # Descending score, ties broken by candidate index for reproducibility.
    order = np.lexsort((np.arange(len(S)), -S))

    W_size = len(state["weak"])
    weak_rsrp = state["weak_rsrp"]

    selected_idx, inc_footprints, union_mask = greedy_select(
        order, state["footprints"], state["xy_m"], state["r_oh"], n_select, overlap_allowance, W_size
    )
    n_selected = len(selected_idx)

    if n_selected == 0:
        warnings.warn(f"Area {state['area']}: no candidate admitted for weights ({w1}, {w2}, {w3}).")
        nan = float("nan")
        return dict(
            n_selected=0, P1=nan, P2=nan, P3=nan, P3_U=nan, P4=nan,
            C_tot=0.0, delta_ovl=nan, mean_composite_score=nan,
            S=S, selected_idx=[], union_mask=union_mask,
        )

    Minc1 = np.array([len(f) for f in inc_footprints], dtype=float)    # eq. 3.26
    union_size = int(union_mask.sum())

    P1 = Minc1.mean()                                                  # eq. 3.28, == |Usel| / n_selected
    P2 = state["M2"][selected_idx].mean()                              # eq. 3.29
    P3 = state["M3"][selected_idx].mean()                              # eq. 3.30
    P3_U = weak_rsrp[union_mask].mean()                                # eq. 3.31
    P4 = union_size / (n_selected * W_size) * 100                      # eq. 3.32
    C_tot = union_size / W_size * 100                                  # eq. 3.33

    sum_F_selected = state["M1"][selected_idx].sum()
    delta_ovl = (1.0 - (union_size / sum_F_selected)) * 100            # eq. 3.34, reported as %

    mean_composite_score = S[selected_idx].mean()                      # eq. 3.35

    return dict(
        n_selected=n_selected, P1=P1, P2=P2, P3=P3, P3_U=P3_U, P4=P4,
        C_tot=C_tot, delta_ovl=delta_ovl, mean_composite_score=mean_composite_score,
        S=S, selected_idx=selected_idx, union_mask=union_mask,
    )


def reporting_metrics(state, selected_idx):
    """Step 11: footprint confidence (eq. 3.11-3.14) and subscriber population bounds
    (eq. 3.15-3.17) for each selected candidate."""
    gamma_hat = state["gamma_hat"]
    distincts = state["count_distincts"]
    rows = []
    for idx in selected_idx:
        F = state["footprints"][idx]
        conf = gamma_hat[F]
        dis = distincts[F]
        rows.append(dict(
            candidate_pool_index=idx,
            mu_gamma=conf.mean(),
            sigma_gamma=conf.std(),          # ddof=0, matching eq. 3.14
            pop_min=dis.max(),               # eq. 3.15
            pop_max=dis.sum(),               # eq. 3.16
            pop_median=np.median(dis),       # eq. 3.17
        ))
    return pd.DataFrame(rows)


def run_sweep(state, settings):
    """Steps 7-11 for every weight set: returns (sweep table, reporting table)."""
    sweep_rows, reporting_frames = [], []
    for i, (w1, w2, w3) in enumerate(WEIGHT_SETS, start=1):
        ws_id = f"ws{i}"
        result = run_weight_set(state, w1, w2, w3, settings.overlap_allowance, settings.n_select)
        sweep_rows.append(dict(
            weight_set=ws_id, w1=w1, w2=w2, w3=w3, n_selected=result["n_selected"],
            P1=result["P1"], P2=result["P2"], P3=result["P3"], P3_U=result["P3_U"],
            P4=result["P4"], C_tot=result["C_tot"],
        ))
        rep_df = reporting_metrics(state, result["selected_idx"])
        if not rep_df.empty:
            cand_info = state["candidates"].iloc[result["selected_idx"]][
                ["s2id20", "latitude", "longitude", "hata_class", "flag"]
            ].reset_index(drop=True)
            rep_df = pd.concat([cand_info, rep_df.reset_index(drop=True)], axis=1)
        rep_df.insert(0, "weight_set", ws_id)
        reporting_frames.append(rep_df)
    return pd.DataFrame(sweep_rows), pd.concat(reporting_frames, ignore_index=True)


# --- balanced weight set -------------------------------------------------------
def balance_scores(df, objectives, label=""):
    """Per objective k (maximised): r_k = 100 * (P_k - min P_k) / min P_k, the change from the lowest value
    over `df` in %, and sf_k = max r_k - r_k, the shortfall from the best weight set in pp; then
    psi_pp = max_k sf_k, the largest shortfall (smaller is better). No weights are applied."""
    scores = pd.DataFrame(index=df.index)
    for name in objectives:
        p = df[name].to_numpy(dtype=float)
        lo, hi = p.min(), p.max()
        if not lo > 0:
            raise ValueError(f"{label} {name}: the relative change needs min {name} > 0, got {lo}.")
        if np.isclose(hi, lo, rtol=OBJECTIVE_RTOL, atol=0):
            warnings.warn(f"{label} {name} is constant ({df[name].iloc[0]}); r_{name} = sf_{name} = 0 for every row.")
            scores[f"r_{name}"] = 0.0
        else:
            scores[f"r_{name}"] = 100.0 * (p - lo) / lo
    for name in objectives:
        scores[f"sf_{name}"] = scores[f"r_{name}"].max() - scores[f"r_{name}"]   # shortfall, pp
    scores["psi_pp"] = scores[[f"sf_{name}" for name in objectives]].max(axis=1)
    return scores


def choose_balanced(sweep_df, objectives, label=""):
    """Score every weight set (n_selected > 0) and return (scored table, balanced row): the set with
    the smallest psi_pp. Ties go to the lowest weight-set number."""
    valid = sweep_df.loc[sweep_df["n_selected"] > 0]
    scored = sweep_df.join(balance_scores(valid, objectives, label))
    order = scored.loc[valid.index].assign(_key=lambda d: d["psi_pp"].round(12))
    best = order.sort_values("_key", ascending=True, kind="stable").iloc[0].drop("_key")
    scored["balanced"] = scored["weight_set"] == best["weight_set"]
    return scored, best


def implied_weights(scored, objectives):
    """Reporting only, never used by choose_balanced: v_k = max r_k / sum_i max r_i, each objective's
    share of the total swing over the weight sets. NaN when every objective is constant."""
    swing = {name: scored[f"r_{name}"].max() for name in objectives}
    total = sum(swing.values())
    return {name: (s / total if total > 0 else np.nan) for name, s in swing.items()}


BALANCED_COLUMNS = (
    ["weight_set", "w1", "w2", "w3", "n_selected", "P1", "P2", "P3_U"]
    + [f"r_{name}" for name in BALANCE_OBJECTIVES]
    + [f"sf_{name}" for name in BALANCE_OBJECTIVES]
    + ["psi_pp", "balanced"]
)


# --- run ------------------------------------------------------------------------
def load_data(areas):
    """Read every input file needed for `areas`. Nothing else reads input data from disk."""
    coverage = pd.read_csv(COVERAGE_CSV)
    topology_all = pd.read_csv(TOPOLOGY_CSV)
    topology, d_avg_km = {}, {}
    for area in areas:
        topology[area], d_avg_km[area] = extended_bs_table(topology_all, area)
    corine = {area: gpd.read_file(CORINE_PATHS[area]) for area in areas}
    dem = {area: read_dem_area(area) for area in areas}

    required = {
        "coverage": (coverage, {"s2id20", "rsrp", "count_samples", "count_distincts", "latitude", "longitude"}),
        "topology": (topology_all, {"s2id20", "latitude", "longitude"}),
        **{f"CORINE {a}": (df, {"Code_18", "geometry"}) for a, df in corine.items()},
    }
    for name, (df, columns) in required.items():
        missing = columns - set(df.columns)
        if missing:
            raise ValueError(f"{name} is missing required column(s): {sorted(missing)}")
    return dict(coverage=coverage, topology=topology, d_avg_km=d_avg_km, corine=corine, dem=dem)


def all_weak_bins_as_candidates(area, weak, data, monitor, log):
    """Exhaustive search (MES): every weak bin is a candidate point."""
    log.append(f"Area {area}: |W| = {len(weak)} -> {len(weak)} candidate points (every weak bin)")
    return weak[["s2id20", "latitude", "longitude"]]


def run_area(area, data, settings, generate_candidates, monitor, log):
    """The whole method for one area. Returns None when the candidate pool is empty."""
    with monitor.stage(area, "weak_bins"):
        weak = weak_bins(data["coverage"], area, settings.min_count_samples, settings.min_count_distincts)
        gamma_range = gamma_bounds(data["coverage"], area)
    points = generate_candidates(area, weak, data, monitor, log)
    with monitor.stage(area, "screening"):
        candidates = screen_candidates(area, points, data["corine"][area], data["dem"][area], log)
    with monitor.stage(area, "mccf_state"):
        state = build_area_state(area, weak, candidates, data["topology"][area], gamma_range, settings, log)
    if state is None:
        return None
    with monitor.stage(area, "weight_sweep"):
        sweep, reporting = run_sweep(state, settings)
    with monitor.stage(area, "balanced_choice"):
        scored, best = choose_balanced(sweep, BALANCE_OBJECTIVES, f"Area {area}")
    return dict(state=state, sweep=sweep, reporting=reporting, scored=scored, best=best,
                n_candidate_points=len(points))


def balanced_summary(area, scored, best):
    row = dict(area=area, **best[["weight_set", "w1", "w2", "w3", "n_selected",
                                  "P1", "P2", "P3_U", "r_P1", "r_P2", "psi_pp"]].to_dict())
    row.update({f"v_{k}": v for k, v in implied_weights(scored, BALANCE_OBJECTIVES).items()})
    return row
