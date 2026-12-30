"""GeoPackage export of the selected sites."""
import geopandas as gpd
import numpy as np

from config import PROJ_CRS
from pipeline.core import disc_polygons, run_weight_set


def export_selection(state, settings, best, path):
    """Two layers: `candidates` (points) and `coverage_circles` (the r_OH discs). Returns the table."""
    result = run_weight_set(state, best["w1"], best["w2"], best["w3"],
                            settings.overlap_allowance, settings.n_select)
    idx = result["selected_idx"]
    table = state["candidates"].iloc[idx][["s2id20", "latitude", "longitude", "hata_class", "flag"]].copy()
    table.insert(0, "selection_order", np.arange(1, len(idx) + 1))
    table["radius_km"] = state["r_oh"][idx]

    points = gpd.GeoDataFrame(
        table, geometry=gpd.points_from_xy(table["longitude"], table["latitude"]), crs="EPSG:4326")
    circles = gpd.GeoDataFrame(
        table, geometry=disc_polygons(state["xy_m"][idx], table["radius_km"].to_numpy()),
        crs=PROJ_CRS).to_crs("EPSG:4326")
    points.to_file(path, layer="candidates", driver="GPKG")
    circles.to_file(path, layer="coverage_circles", driver="GPKG")
    return table
