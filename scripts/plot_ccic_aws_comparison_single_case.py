"""
Plot one matched SLSTR / AWS pair from collocations_slstr_aws.csv:
left panel SLSTR illumination flag, middle panel SLSTR ice water path,
right panel AWS frozen water path.
"""

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, ListedColormap, BoundaryNorm
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
import cmcrameri as cmcr
import cmocean as cmc
import matplotlib.ticker as mticker

plt.style.use("../plotstyling.mplstyle")

CSV = "collocations_slstr_aws.csv"
MATCH = 5               # row of the CSV to plot
AWS_VAR = "fwp_mean"    # name of the frozen water path variable in the AWS files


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
    gl.xlabel_style = {"size": 10}
    gl.ylabel_style = {"size": 10}


fwp_norm = LogNorm(vmin=1e-2, vmax=1e0)
geo = ccrs.PlateCarree()

# ---- load the matched pair ----
row = pd.read_csv(CSV).iloc[MATCH]
print("SLSTR:", row["cloud_file"])
print("AWS:  ", row["aws_file"])

# SLSTR: ice clouds, daylight only; g/m2 to kg/m2 to match AWS
# (decode_times=False: the Julian Day time units do not decode correctly)
ds = xr.open_dataset(row["cloud_file"], decode_times=False)
iwp = ds["cwp"].where((ds["phase"] == 2) & (ds["illum"] == 1)) / 1000.0

ds_aws = xr.open_dataset(row["aws_file"])
fwp = ds_aws[AWS_VAR]
if "quantile" in fwp.dims:
    fwp = fwp.sel(quantile=0.5, method="nearest")  # median

# ---- shared map extent: the SLSTR granule, with a little room around it ----
lon_lo, lon_hi = float(ds["lon"].min()), float(ds["lon"].max())
lat_lo, lat_hi = float(ds["lat"].min()), float(ds["lat"].max())
extent = [lon_lo - 2, lon_hi + 2, max(lat_lo - 2, 50), min(lat_hi + 2, 90)]

fig, (ax_ill, ax_cci, ax_aws) = plt.subplots(
    1, 3, figsize=(36, 12), subplot_kw={"projection": ccrs.NorthPolarStereo()}
)

# ---- SLSTR illumination: 1 = day, 2 = twilight, 3 = night ----
ax = ax_ill
style_map(ax)
ax.set_extent(extent, crs=geo)
ill_cmap = ListedColormap(["gold", "mediumpurple", "midnightblue"])
ill_norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5], ill_cmap.N)
ill = ax.pcolormesh(ds["lon"], ds["lat"], ds["illum"], cmap=ill_cmap, norm=ill_norm,
                    transform=geo, zorder=2)
ax.set_title(f"SLSTR illumination\n"
             f"{row['cloud_start'][:16]} to {row['cloud_end'][11:16]} UTC")
cb = fig.colorbar(ill, ax=ax_ill, orientation="horizontal", shrink=0.8, pad=0.04,
                  ticks=[1, 2, 3])
cb.ax.set_xticklabels(["day", "twilight", "night"])

# ---- SLSTR ice water path ----
ax = ax_cci
style_map(ax)
ax.set_extent(extent, crs=geo)
mesh = ax.pcolormesh(ds["lon"], ds["lat"], iwp, norm=fwp_norm, cmap=cmc.cm.ice,
                     transform=geo, zorder=2)
ax.set_title(f"SLSTR ice water path, daylight ({int(iwp.notnull().sum())} pixels)\n"
             f"{row['cloud_start'][:16]} to {row['cloud_end'][11:16]} UTC")

# ---- AWS ----
ax = ax_aws
style_map(ax)
#ax.set_extent(extent, crs=geo)
# scatter instead of pcolormesh: the AWS lat/lon contain NaNs, which
# pcolormesh cannot handle (scatter just skips those points)
ax.scatter(ds_aws["longitude"].values.ravel(), ds_aws["latitude"].values.ravel(),
           c=fwp.values.ravel(), s=20, ec="none", norm=fwp_norm, cmap=cmc.cm.ice,
           transform=geo, zorder=2)
ax.set_title(f"AWS frozen water path\n"
             f"{row['aws_start'][:16]} to {row['aws_end'][:16]} UTC")

fig.colorbar(mesh, ax=[ax_cci, ax_aws], orientation="horizontal", shrink=0.5, pad=0.04,
             extend="both", label=r"IWP / FWP [kg m$^{-2}$]")

# save before show: after the window is closed the figure can be empty
fig.savefig(f"../figures/cci_comparison/single_case_{MATCH}.png", dpi=300,
            bbox_inches="tight", pad_inches=0.1)