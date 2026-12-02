"""
Footprint statistics of SLSTR (Cloud CCI) ice and liquid water path and AWS
frozen and liquid water path, for the collocations in collocations_slstr_aws.csv.

For every SLSTR granule:
  1. Take the AWS footprints observed within +/- MAX_DT of the granule.
  2. For each footprint, take the daylight SLSTR pixels (with a phase) within
     RADIUS_KM of the footprint centre, and compute their plain means:
       FWP: ice -> cwp, clear / aerosol -> 0, liquid -> NaN or 0 (LIQUID_AS_NAN)
       LWP: liquid -> cwp, clear / aerosol -> 0, ice -> NaN or 0 (ICE_AS_NAN)
       NaN pixels are ignored in the means.
  3. If a granule matches several AWS files, keep, in each OVERPASS_BOX_DEG
     lat/lon box, only the footprints of the AWS file closest in time.
  4. FWP: keep footprints where at least MIN_ICE_FRACTION of the SLSTR pixels
     (with a phase) within the radius are ice.
     LWP: keep footprints where at least MIN_LIQUID_FRACTION of them are liquid.

Each kept footprint gives one pair per quantity: (SLSTR mean within the radius,
AWS value).

Output variables: FWP keeps the original names (count_slstr, count_aws,
n_footprints, joint_count, ...); LWP has the same names with the suffix _lwp
(count_slstr_lwp, count_aws_lwp, n_footprints_lwp, joint_count_lwp, ...).

1D histograms: both values are histogrammed with BINS. Values below BINS[0]
(including 0) and above BINS[-1] are counted separately.
PDF normalised by ALL footprints (including those outside the bins):

    pdf = count / (n_footprints * bin_width)

2D histogram: joint_count, rows = SLSTR (x), columns = AWS (y), with edges
BINS_2D = [0, BINS...]. The first bin, 0 to BINS[0], holds values below
BINS[0], including 0. Footprints above BINS[-1] in either dataset are left out
and counted in n_outside_2d. For p(AWS | SLSTR), use
plot_utils.conditional_probability_from_counts.
"""

import os

import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree

CSV = "collocations_slstr_aws.csv"
OUT_NC = "../data/fwp_histograms_slstr_aws.nc"
AWS_VAR = "fwp_mean"       # name of the frozen water path variable in the AWS files
AWS_LWP_VAR = "lwp_mean"   # name of the liquid water path variable in the AWS files

RADIUS_KM = 15.0                   # SLSTR pixels within this distance of the AWS footprint centre
MAX_DT = np.timedelta64(60, "m")   # max AWS - SLSTR time difference
MIN_ICE_FRACTION = 0.9             # FWP: min fraction of SLSTR pixels (with a phase) that are ice
MIN_LIQUID_FRACTION = 0.9          # LWP: min fraction of SLSTR pixels (with a phase) that are liquid
LIQUID_AS_NAN = True               # True: liquid pixels ignored in the SLSTR FWP mean; False: count as 0
ICE_AS_NAN = True                  # True: ice pixels ignored in the SLSTR LWP mean; False: count as 0
OVERPASS_BOX_DEG = 0.5             # box size for choosing the closest-in-time AWS overpass

N_GRANULES = None                     # number of SLSTR granules to process (None for all)

BINS = np.logspace(-3, 2, 100)            # kg m-2, 1D histograms
BINS_2D = np.concatenate([[0.0], BINS])   # kg m-2, 2D histogram: first bin is 0 to BINS[0]

EARTH_RADIUS_KM = 6371.0

# for each quantity: (SLSTR column, AWS column, phase-fraction column, min fraction,
#                     suffix of the output variable names)
QUANTITIES = {
    "fwp": ("slstr_fwp", "aws_fwp", "ice_fraction", MIN_ICE_FRACTION, ""),
    "lwp": ("slstr_lwp", "aws_lwp", "liquid_fraction", MIN_LIQUID_FRACTION, "_lwp"),
}


def to_xyz(lat, lon):
    """Points on the unit sphere, so distances work everywhere, including near the pole."""
    lat, lon = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(lat) * np.cos(lon),
                            np.cos(lat) * np.sin(lon),
                            np.sin(lat)])


def box_keys(lat, lon, res=OVERPASS_BOX_DEG):
    """One number per point identifying its res-degree lat/lon box."""
    return np.floor(lat / res) * 10000 + np.floor(lon / res)


def load_slstr(f):
    """Daylight SLSTR pixels with a phase: positions (xyz), IWP and LWP [kg m-2],
    and ice and liquid flags."""
    # decode_times=False: the Julian Day time units do not decode correctly
    with xr.open_dataset(f, decode_times=False) as ds:
        lat = ds["lat"].values.ravel()
        lon = ds["lon"].values.ravel()
        phase = ds["phase"].values.ravel()
        illum = ds["illum"].values.ravel()
        cwp = ds["cwp"].values.ravel()

    keep = (illum == 1) & np.isfinite(phase) & np.isfinite(lat) & np.isfinite(lon)
    lat, lon, phase, cwp = lat[keep], lon[keep], phase[keep], cwp[keep]

    ice = phase == 2
    liquid = phase == 1
    clear = (phase == 0) | ((phase >= 3) & (phase <= 10))

    iwp = np.full(phase.shape, np.nan)
    iwp[clear] = 0.0
    if not LIQUID_AS_NAN:
        iwp[liquid] = 0.0
    iwp[ice] = cwp[ice] / 1000.0     # g m-2 to kg m-2 (NaN cwp stays NaN)

    lwp = np.full(phase.shape, np.nan)
    lwp[clear] = 0.0
    if not ICE_AS_NAN:
        lwp[ice] = 0.0
    lwp[liquid] = cwp[liquid] / 1000.0

    return to_xyz(lat, lon), iwp, lwp, ice, liquid


# AWS arrays, read once per file and reused for every granule
aws_cache = {}


def aws_values(d, name):
    v = d[name]
    if "quantile" in v.dims:
        v = v.sel(quantile=0.5, method="nearest")  # median
    return v.values.ravel()


def load_aws(f):
    if f not in aws_cache:
        with xr.open_dataset(f) as d:
            aws_cache[f] = (
                d["latitude"].values.ravel(),
                d["longitude"].values.ravel(),
                aws_values(d, AWS_VAR),
                aws_values(d, AWS_LWP_VAR),
                d["scan"].broadcast_like(d["latitude"]).values.ravel(),
            )
    return aws_cache[f]


def footprint_pairs(tree, iwp, lwp, ice, liquid, af, t0, t1):
    """SLSTR means within RADIUS_KM of each time-close AWS footprint of one AWS file."""
    lat, lon, fwp, lwp_aws, time = load_aws(af)
    ok = ((time >= t0 - MAX_DT) & (time <= t1 + MAX_DT)
          & np.isfinite(lat) & np.isfinite(lon)
          & (np.isfinite(fwp) | np.isfinite(lwp_aws)))
    if not ok.any():
        return None
    lat, lon, fwp, lwp_aws, time = lat[ok], lon[ok], fwp[ok], lwp_aws[ok], time[ok]

    # SLSTR pixels within the radius of each footprint
    # (straight-line distance through the sphere; at these distances the same as along the surface)
    neighbours = tree.query_ball_point(to_xyz(lat, lon), r=RADIUS_KM / EARTH_RADIUS_KM)
    n_fp = len(neighbours)
    n_pix = np.array([len(nb) for nb in neighbours])
    if n_pix.sum() == 0:
        return None
    pix = np.concatenate([np.asarray(nb, dtype=np.int64) for nb in neighbours])
    fp = np.repeat(np.arange(n_fp), n_pix)

    def footprint_mean(v):
        """Mean of the non-NaN pixel values per footprint (NaN if none)."""
        used = np.isfinite(v[pix])
        n_used = np.bincount(fp, weights=used, minlength=n_fp)
        total = np.bincount(fp[used], weights=v[pix][used], minlength=n_fp)
        with np.errstate(invalid="ignore", divide="ignore"):
            return total / n_used

    n_ice = np.bincount(fp, weights=ice[pix], minlength=n_fp)
    n_liquid = np.bincount(fp, weights=liquid[pix], minlength=n_fp)

    with np.errstate(invalid="ignore", divide="ignore"):
        out = pd.DataFrame({
            "slstr_fwp": footprint_mean(iwp),
            "slstr_lwp": footprint_mean(lwp),
            "aws_fwp": fwp,
            "aws_lwp": lwp_aws,
            "ice_fraction": n_ice / n_pix,          # ice pixels / pixels with a phase
            "liquid_fraction": n_liquid / n_pix,    # liquid pixels / pixels with a phase
            "n_slstr_pixels": n_pix,
            "dt_minutes": np.abs((time - (t0 + (t1 - t0) / 2)) / np.timedelta64(1, "m")),
            "box": box_keys(lat, lon),
            "aws_file": af,
        })
    # footprints with at least one SLSTR pixel
    return out[n_pix > 0]


def histogram(values):
    """Counts in BINS, plus counts below BINS[0] and above BINS[-1]."""
    counts, _ = np.histogram(values, bins=BINS)
    return counts, int((values < BINS[0]).sum()), int((values > BINS[-1]).sum())


# ---- granules to process ----
pairs = pd.read_csv(CSV)
granules = sorted(pairs["cloud_file"].unique())
if N_GRANULES is not None:
    granules = granules[:N_GRANULES]
print(f"Processing {len(granules)} of {pairs['cloud_file'].nunique()} SLSTR granules")

n_bins = len(BINS) - 1
n_bins_2d = len(BINS_2D) - 1
stats = {
    q: {
        "count": {name: np.zeros(n_bins, dtype=np.int64) for name in ("slstr", "aws")},
        "below": {"slstr": 0, "aws": 0},
        "above": {"slstr": 0, "aws": 0},
        # 2D joint histogram: rows = SLSTR (x), columns = AWS (y)
        "joint": np.zeros((n_bins_2d, n_bins_2d), dtype=np.int64),
        "outside_2d": 0,
        "n": 0,
    }
    for q in QUANTITIES
}
n_granules_used = 0

for i, f in enumerate(granules, 1):
    rows = pairs[pairs["cloud_file"] == f]
    print(f"[{i}/{len(granules)}] {f.split('/')[-1]}  ({len(rows)} AWS files)")
    try:
        xyz, iwp, lwp, ice, liquid = load_slstr(f)
        if len(iwp) == 0:
            print("  no daylight SLSTR pixels")
            continue
        tree = cKDTree(xyz)
        t0 = np.datetime64(pd.Timestamp(rows["cloud_start"].iloc[0]), "ns")
        t1 = np.datetime64(pd.Timestamp(rows["cloud_end"].iloc[0]), "ns")

        # footprints with SLSTR pixels, from every matching AWS file
        found = [footprint_pairs(tree, iwp, lwp, ice, liquid, af, t0, t1)
                 for af in rows["aws_file"]]
        found = [fp for fp in found if fp is not None and len(fp)]
        if not found:
            print("  no AWS footprints with SLSTR pixels")
            continue
        fps = pd.concat(found, ignore_index=True)

        # several AWS overpasses: in each box, keep the file closest in time
        best = (fps.groupby(["box", "aws_file"])["dt_minutes"].mean()
                   .reset_index()
                   .sort_values("dt_minutes")
                   .drop_duplicates("box"))
        fps = fps.merge(best[["box", "aws_file"]], on=["box", "aws_file"])
    except Exception as e:
        # one bad file should not stop the whole loop
        print(f"  failed: {e}")
        continue

    used_granule = False
    summary = []
    for q, (col_slstr, col_aws, col_frac, min_frac, _) in QUANTITIES.items():
        # footprints with enough of this phase, and a valid value in both datasets
        sel = fps[(fps[col_frac] >= min_frac)
                  & np.isfinite(fps[col_slstr]) & np.isfinite(fps[col_aws])]
        summary.append(f"{q}: {len(sel)}")
        if len(sel) == 0:
            continue
        s = stats[q]

        # 1D histograms
        for name, col in (("slstr", col_slstr), ("aws", col_aws)):
            counts, below, above = histogram(sel[col].values)
            s["count"][name] += counts
            s["below"][name] += below
            s["above"][name] += above

        # 2D joint histogram, SLSTR (x) vs AWS (y)
        jc, _, _ = np.histogram2d(sel[col_slstr].values, sel[col_aws].values,
                                  bins=[BINS_2D, BINS_2D])
        s["joint"] += jc.astype(np.int64)
        s["outside_2d"] += len(sel) - int(jc.sum())
        s["n"] += len(sel)
        used_granule = True

    print(f"  {len(fps)} footprints with SLSTR pixels, kept: " + ", ".join(summary))
    n_granules_used += int(used_granule)

# ---- save ----
lower, upper = BINS[:-1], BINS[1:]
data_vars = {}
for q, (_, _, col_frac, min_frac, sfx) in QUANTITIES.items():
    s = stats[q]
    Q = q.upper()
    data_vars.update({
        f"count_slstr{sfx}": ("bin", s["count"]["slstr"],
                              {"long_name": f"number of footprints, SLSTR mean {Q} within the radius"}),
        f"count_aws{sfx}": ("bin", s["count"]["aws"],
                            {"long_name": f"number of footprints, AWS {Q}"}),
        f"n_below_slstr{sfx}": ((), s["below"]["slstr"],
                                {"long_name": f"SLSTR {Q} values below the lowest bin edge (incl. 0)"}),
        f"n_below_aws{sfx}": ((), s["below"]["aws"],
                              {"long_name": f"AWS {Q} values below the lowest bin edge (incl. 0)"}),
        f"n_above_slstr{sfx}": ((), s["above"]["slstr"],
                                {"long_name": f"SLSTR {Q} values above the highest bin edge"}),
        f"n_above_aws{sfx}": ((), s["above"]["aws"],
                              {"long_name": f"AWS {Q} values above the highest bin edge"}),
        f"n_footprints{sfx}": ((), s["n"],
                               {"long_name": f"total number of collocated AWS footprints for {Q} "
                                             f"({col_frac} >= {min_frac}; same for both datasets)"}),
        f"joint_count{sfx}": (("bin_slstr", "bin_aws"), s["joint"],
                              {"long_name": f"number of footprints, {Q}, "
                                            "rows = SLSTR (x), columns = AWS (y)",
                               "bin_edges": "bin_edges_2d for both axes"}),
        f"n_outside_2d{sfx}": ((), s["outside_2d"],
                               {"long_name": f"{Q} footprints outside the 2D bins (above the "
                                             "highest edge in either dataset)"}),
    })

out = xr.Dataset(
    data_vars=data_vars,
    coords={
        "bin": ("bin", np.sqrt(lower * upper),
                {"long_name": "bin centre (geometric)", "units": "kg m-2"}),
        "bin_lower": ("bin", lower, {"units": "kg m-2"}),
        "bin_upper": ("bin", upper, {"units": "kg m-2"}),
        "bin_width": ("bin", upper - lower, {"units": "kg m-2"}),
        "bin_edges": ("edge", BINS, {"units": "kg m-2"}),
        "bin_edges_2d": ("edge_2d", BINS_2D,
                         {"long_name": "2D histogram bin edges, first bin is 0 to bin_edges[0]",
                          "units": "kg m-2"}),
    },
    attrs={
        "title": "Histograms of SLSTR IWP and LWP averaged over AWS footprints, "
                 "and AWS FWP and LWP",
        "variable_names": "FWP: no suffix (count_slstr, joint_count, ...); "
                          "LWP: suffix _lwp (count_slstr_lwp, joint_count_lwp, ...)",
        "pdf_formula": "pdf = count / (n_footprints * bin_width), normalised by all footprints",
        "collocation_csv": CSV,
        "n_granules": n_granules_used,
        "radius_km": RADIUS_KM,
        "max_dt_minutes": int(MAX_DT / np.timedelta64(1, "m")),
        "min_ice_fraction": MIN_ICE_FRACTION,
        "min_liquid_fraction": MIN_LIQUID_FRACTION,
        "liquid_as_nan": int(LIQUID_AS_NAN),
        "ice_as_nan": int(ICE_AS_NAN),
        "slstr_mean": "plain mean of daylight SLSTR pixels within radius_km of the AWS "
                      "footprint centre: ice -> cwp, clear/aerosol -> 0, liquid -> "
                      + ("ignored" if LIQUID_AS_NAN else "0"),
        "slstr_lwp_mean": "plain mean of daylight SLSTR pixels within radius_km of the AWS "
                          "footprint centre: liquid -> cwp, clear/aerosol -> 0, ice -> "
                          + ("ignored" if ICE_AS_NAN else "0"),
        "aws_variable": AWS_VAR,
        "aws_lwp_variable": AWS_LWP_VAR,
        "duplicate_handling": f"in each {OVERPASS_BOX_DEG} deg box, only footprints of the "
                              "AWS file closest in time are used",
    },
)
# write to a temporary file, then move it into place: this works even if the
# old file is still open elsewhere (e.g. in a notebook), and a crash while
# writing never leaves a half-written OUT_NC behind
tmp = f"{OUT_NC}.tmp"
out.to_netcdf(tmp)
os.replace(tmp, OUT_NC)

print(f"\n{n_granules_used} granules used")
for q in QUANTITIES:
    s = stats[q]
    print(f"{q.upper()}: {s['n']} collocated footprints")
    for name in ("slstr", "aws"):
        print(f"  {name:5s}: {s['count'][name].sum()} in bins, "
              f"{s['below'][name]} below, {s['above'][name]} above")
    print(f"  2D   : {s['joint'].sum()} in bins, {s['outside_2d']} outside")
print(f"Saved to {OUT_NC}")