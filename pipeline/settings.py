"""The run settings a user chooses at the top of a notebook."""
from dataclasses import dataclass

# Okumura-Hata coverage radius (km) per planning target (dBm) and land class.
HATA_RADIUS_BY_TARGET_KM = {
    -70: {"Urban": 0.27, "Suburban": 0.50, "Rural": 1.63},
    -80: {"Urban": 0.52, "Suburban": 0.96, "Rural": 3.13},
    -90: {"Urban": 1.00, "Suburban": 1.84, "Rural": 6.02},
}
# Weak-bin filter: (minimum count_samples, minimum count_distincts).
BIN_FILTERS = {"F0": (1, 1), "F1": (2, 2), "F2": (3, 3)}


@dataclass(frozen=True)
class Settings:
    areas: tuple
    p_target_dbm: int
    bin_filter: str
    overlap_allowance: float
    m2_thres: float
    n_select: int

    def __post_init__(self):
        areas = (self.areas,) if isinstance(self.areas, str) else tuple(self.areas)
        object.__setattr__(self, "areas", areas)
        if not areas or set(areas) - {"A", "B"}:
            raise ValueError(f'areas must be "A", "B" or both, got {areas}')
        if self.p_target_dbm not in HATA_RADIUS_BY_TARGET_KM:
            raise ValueError(f"p_target_dbm must be one of {sorted(HATA_RADIUS_BY_TARGET_KM)}")
        if self.bin_filter not in BIN_FILTERS:
            raise ValueError(f"bin_filter must be one of {sorted(BIN_FILTERS)}")
        if not 0 <= self.overlap_allowance <= 1:
            raise ValueError("overlap_allowance is a fraction between 0 and 1")
        if self.n_select < 1:
            raise ValueError("n_select must be at least 1")

    @property
    def hata_radius_km(self):
        return HATA_RADIUS_BY_TARGET_KM[self.p_target_dbm]

    @property
    def min_count_samples(self):
        return BIN_FILTERS[self.bin_filter][0]

    @property
    def min_count_distincts(self):
        return BIN_FILTERS[self.bin_filter][1]

    def tag(self, method, areas=None):
        """Name of a run, used for its output folder and file names."""
        return (f"{method}_{-self.p_target_dbm}_{self.bin_filter}_ovl{self.overlap_allowance * 100:g}"
                f"_m2-{self.m2_thres:g}_n{self.n_select}_area{''.join(areas or self.areas)}")
