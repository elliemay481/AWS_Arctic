"""
Plot every matched SLSTR / AWS pair in collocations_slstr_aws.csv,
shared grid cells only (GRID_RES degree lat/lon cells containing both daylight
SLSTR pixels and AWS footprints observed within +/- MAX_DT of the granule).

Shows where each dataset puts ice and liquid, e.g. whether AWS reports liquid
as well as ice under SLSTR's supercooled-liquid tops.

Top row:    AWS frozen water path  | AWS liquid water path   | (empty)
Bottom row: SLSTR ice water path   | SLSTR liquid water path | SLSTR cloud type (Pavolonis)
"""

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
import cmocean as cmc
import matplotlib.ticker as mticker

plt.style.use("../plotstyling.mplstyle")

CSV = "collocations_slstr_aws.csv"
OUT_DIR = "../figures/cci_comparison_fwp_lwp"
AWS_FWP_VAR = "fwp_mean"   # frozen water path variable in the AWS files
AWS_LWP_VAR = "lwp_mean"   # liquid water path variable in the AWS files
GRID_RES = 0.5             # grid cell size in degrees
MAX_DT = np.timedelta64(60, "m")  # max AWS - SLSTR time difference

# SLSTR panels: how to treat pixels of the other phase
#   LIQUID_AS_NAN: in the SLSTR FWP panel, liquid-topped pixels are NaN (True) or 0 (False)
#   ICE_AS_NAN:    in the SLSTR LWP panel, ice-topped pixels are NaN (True) or 0 (False)
# (a liquid top can hide ice below, and an ice top can hide liquid below,
#  so 0 is not necessarily the true value)
LIQUID_AS_NAN = False
ICE_AS_NAN = False

# ---- category definitions for the two categorical panels ----
# phase: (label, colour, phase values)
PHASE_CATS = [
    ("clear", "black", [0]),
    ("ice", "#3B82F6", [2]),
    ("liquid", "#FBBF24", [1]),
    ("aerosol", "#E5E7EB", list(range(3, 11))),
]
# Pavolonis cloud type, grouped: (label, colour, cldtype values)
# (cldtype 1 and 10 are N/A and left blank)
CLDTYPE_CATS = [
    ("clear", "black", [0, 11, 12]),
    ("warm liquid / fog", "#FFD700", [2, 3]),
    ("supercooled liquid", "#F7CAC9", [4]),
    ("mixed", "#FF6F61", [5]),
    ("ice (opaque, cirrus)", "#92A8D1", [6, 7, 9]),
    ("multi-layer (overlap)", "#6B5B93", [8]),
]


def style_map(ax, scale="50m"):
    """Same look as the collocation maps, at a fixed level of detail."""
    ax.add_feature(cfeature.OCEAN.with_scale(scale), facecolor="lightgrey", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale(scale), facecolor="dimgrey", zorder=0)
    ax.add_feature(cfeature.BORDERS.with_scale(scale), edgecolor="white", linewidth=0.5, zorder=1)
    ax.coastlines(resolution=scale, color="white", linewidth=0.8, zorder=10)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, x_inline=False, y_inline=False)
    # denser lines, so a small extent still gets several of each
    gl.xlocator = mticker.FixedLocator(np.arange(-180, 181, 10))
    gl.ylocator = mticker.FixedLocator(np.arange(50, 91, 5))
    # plain "30E" / "70N" labels (no degree symbol)
    gl.xformatter = LongitudeFormatter(degree_symbol="")
    gl.yformatter = LatitudeFormatter(degree_symbol="")
    gl.xlabel_style = {"size": 16}
    gl.ylabel_style = {"size": 16}


def cell_keys(lat, lon, res=GRID_RES):
    """One number per point identifying its res-degree lat/lon grid cell (NaN if invalid)."""
    return np.floor(lat / res) * 10000 + np.floor(lon / res)


def padded_extent(lat, lon, pad=1):
    """Map extent around the valid points, with pad degrees of room."""
    return [np.nanmin(lon) - pad, np.nanmax(lon) + pad,
            max(np.nanmin(lat) - pad, 50), min(np.nanmax(lat) + pad, 90)]


def categorise(values, cats):
    """Map raw flag values to category index 0..len(cats)-1 (NaN if in no category)."""
    out = np.full(values.shape, np.nan)
    for i, (_, _, flag_values) in enumerate(cats):
        out[np.isin(values, flag_values)] = i
    return out


def plot_categories(ax, lon, lat, cat, cats):
    """Draw a categorical map with one fixed colour per category, plus a legend."""
    colours = [c for _, c, _ in cats]
    cmap = ListedColormap(colours)
    norm = BoundaryNorm(np.arange(len(cats) + 1) - 0.5, len(cats))
    ax.pcolormesh(lon, lat, np.ma.masked_invalid(cat), cmap=cmap, norm=norm,
                  transform=geo, zorder=2)
    handles = [Patch(facecolor=c, edgecolor="black", label=lab) for lab, c, _ in cats]
    leg = ax.legend(handles=handles, loc="lower left", fontsize=12, framealpha=0.9)
    leg.set_zorder(20)


wp_norm = LogNorm(vmin=1e-2, vmax=1e0)    # FWP
lwp_norm = LogNorm(vmin=1e-2, vmax=2e-1)  # LWP
geo = ccrs.PlateCarree()

# values below vmin, including 0, are drawn in the lowest colour of the colormap
# (a log scale cannot show 0 itself, so zeros are nudged just below vmin)
ice_cmap = cmc.cm.ice.copy()
ice_cmap.set_under(ice_cmap(0))
liq_cmap = cmc.cm.rain_r.copy()
liq_cmap.set_under(liq_cmap(0))


def for_log(v):
    return np.where(v == 0, 1e-6, v)


def load_aws_var(ds_aws, name):
    v = ds_aws[name]
    if "quantile" in v.dims:
        v = v.sel(quantile=0.5, method="nearest")  # median
    return v.values


def plot_pair(row, idx):
    """Make and save the 2x3 figure for one CSV row. Returns False if skipped."""

    # ---- SLSTR, daylight only ----
    # (decode_times=False: the Julian Day time units do not decode correctly)
    #   FWP panel: ice -> cwp, clear/aerosol -> 0, liquid -> NaN or 0 (LIQUID_AS_NAN)
    #   LWP panel: liquid -> cwp, clear/aerosol -> 0, ice -> NaN or 0 (ICE_AS_NAN)
    #   no phase (NaN), not daylight, NaN cwp -> NaN
    with xr.open_dataset(row["cloud_file"], decode_times=False) as ds:
        phase = ds["phase"]
        day = ds["illum"] == 1
        clear = (phase == 0) | ((phase >= 3) & (phase <= 10))
        cwp = ds["cwp"] / 1000.0      # g m-2 to kg m-2

        zero_fwp = clear if LIQUID_AS_NAN else (clear | (phase == 1))
        fwp_cci = xr.where(phase == 2, cwp, xr.where(zero_fwp, 0.0, np.nan)).where(day)

        zero_lwp = clear if ICE_AS_NAN else (clear | (phase == 2))
        lwp_cci = xr.where(phase == 1, cwp, xr.where(zero_lwp, 0.0, np.nan)).where(day)

        cci_lat, cci_lon = ds["lat"].values, ds["lon"].values
        fwp_cci, lwp_cci = fwp_cci.values, lwp_cci.values
        phase_cat = categorise(phase.where(day).values, PHASE_CATS)
        ctype_cat = categorise(ds["cldtype"].isel(views=0).where(day).values, CLDTYPE_CATS)

    # ---- AWS ----
    with xr.open_dataset(row["aws_file"]) as ds_aws:
        aws_lat = ds_aws["latitude"].values
        aws_lon = ds_aws["longitude"].values
        fwp_aws = load_aws_var(ds_aws, AWS_FWP_VAR)
        lwp_aws = load_aws_var(ds_aws, AWS_LWP_VAR)
        aws_time = ds_aws["scan"].broadcast_like(ds_aws["latitude"]).values

    # ---- AWS footprints observed within +/- MAX_DT of the SLSTR granule ----
    t0 = np.datetime64(pd.Timestamp(row["cloud_start"]))
    t1 = np.datetime64(pd.Timestamp(row["cloud_end"]))
    aws_in_time = (aws_time >= t0 - MAX_DT) & (aws_time <= t1 + MAX_DT)

    # ---- shared grid cells: daylight SLSTR pixels with a phase AND close-in-time AWS ----
    cci_keys = cell_keys(cci_lat, cci_lon)
    aws_keys = cell_keys(aws_lat, aws_lon)
    valid = np.isfinite(phase_cat)
    shared = np.intersect1d(cci_keys[valid], aws_keys[np.isfinite(aws_keys) & aws_in_time])
    if shared.size == 0:
        print("  no shared grid cells, skipped")
        return False

    cci_in = np.isin(cci_keys, shared)
    fwp_cci_shared = np.where(cci_in, fwp_cci, np.nan)
    lwp_cci_shared = np.where(cci_in, lwp_cci, np.nan)
    ctype_shared = np.where(cci_in, ctype_cat, np.nan)

    aws_in = np.isin(aws_keys, shared) & aws_in_time
    fwp_sel = aws_in & np.isfinite(fwp_aws)
    lwp_sel = aws_in & np.isfinite(lwp_aws)
    if not fwp_sel.any():
        print("  no valid AWS FWP in the shared cells, skipped")
        return False

    # zoom to the ice pixels within the shared cells (fall back to all shared pixels)
    ice_in = cci_in & (phase_cat == 1)    # 1 = "ice" in PHASE_CATS
    zoom = ice_in if ice_in.any() else (cci_in & valid)
    extent = padded_extent(cci_lat[zoom], cci_lon[zoom])

    fig, axes = plt.subplots(
        2, 3, figsize=(32, 20), subplot_kw={"projection": ccrs.NorthPolarStereo()},
        gridspec_kw={"wspace": 0.05, "hspace": 0.1},
    )
    (ax_aws_f, ax_aws_l, ax_empty), (ax_cci_f, ax_cci_l, ax_ct) = axes
    ax_empty.set_visible(False)      # no AWS panel above the cloud type
    for ax in (ax_aws_f, ax_aws_l, ax_cci_f, ax_cci_l, ax_ct):
        style_map(ax)
        ax.set_extent(extent, crs=geo)

    time_cci = f"{row['cloud_start'][:16]} to {row['cloud_end'][11:16]} UTC"
    span_lo = np.datetime_as_string(aws_time[fwp_sel].min(), unit="m").replace("T", " ")
    span_hi = np.datetime_as_string(aws_time[fwp_sel].max(), unit="m").replace("T", " ")
    time_aws = f"{span_lo} to {span_hi[11:]} UTC"

    # ---- top row: AWS FWP and LWP (third panel empty) ----
    ax = ax_aws_f
    ax.scatter(aws_lon[fwp_sel], aws_lat[fwp_sel], c=for_log(fwp_aws[fwp_sel]),
               s=15, ec="none", norm=wp_norm, cmap=ice_cmap, transform=geo, zorder=2)
    ax.set_title(f"AWS frozen water path\n{time_aws}")

    ax = ax_aws_l
    ax.scatter(aws_lon[lwp_sel], aws_lat[lwp_sel], c=for_log(lwp_aws[lwp_sel]),
               s=15, ec="none", norm=lwp_norm, cmap=liq_cmap, transform=geo, zorder=2)
    ax.set_title(f"AWS liquid water path\n{time_aws}")

    # ---- bottom row: SLSTR FWP, LWP and cloud type ----
    ax = ax_cci_f
    m_fwp = ax.pcolormesh(cci_lon, cci_lat, for_log(fwp_cci_shared), norm=wp_norm,
                          cmap=ice_cmap, transform=geo, zorder=2)
    ax.set_title(f"SLSTR ice water path\n{time_cci}")

    ax = ax_cci_l
    m_lwp = ax.pcolormesh(cci_lon, cci_lat, for_log(lwp_cci_shared), norm=lwp_norm,
                          cmap=liq_cmap, transform=geo, zorder=2)
    ax.set_title(f"SLSTR liquid water path\n{time_cci}")

    plot_categories(ax_ct, cci_lon, cci_lat, ctype_shared, CLDTYPE_CATS)
    ax_ct.set_title(f"SLSTR cloud type\n{time_cci}")

    # ---- one colorbar under each water path column ----
    # in separate axes placed below the bottom-row maps (in their own axes
    # coordinates), so the maps keep the same size as the cloud type panel
    for ax, mappable, label in ((ax_cci_f, m_fwp, r"FWP [kg m$^{-2}$]"),
                                (ax_cci_l, m_lwp, r"LWP [kg m$^{-2}$]")):
        cax = ax.inset_axes([0.1, -0.14, 0.8, 0.04])
        fig.colorbar(mappable, cax=cax, orientation="horizontal", extend="both", label=label)

    fig.savefig(f"{OUT_DIR}/fwp_lwp_case_{idx}.png", dpi=300,
                bbox_inches="tight", pad_inches=0.1)
    # close each figure, otherwise memory fills up over many plots
    plt.close(fig)
    return True


# ---- loop over all collocations ----
df = pd.read_csv(CSV)
n_done = 0
for idx, row in df.iterrows():
    print(f"[{idx + 1}/{len(df)}] {row['cloud_start'][:16]}  "
          f"{row['cloud_file'].split('/')[-1]}")
    try:
        if plot_pair(row, idx):
            n_done += 1
    except Exception as e:
        # one bad file should not stop the whole loop
        print(f"  failed: {e}")
        plt.close("all")

print(f"{n_done} of {len(df)} figures saved to {OUT_DIR}")