import xarray as xr
import numpy as np
from tqdm import tqdm
from pathlib import Path

from vae_sst.paths import CLIMATOLOGY_DIR

DATASET = Path("anom_dataset_sequential")
TEST_YEARS = list(range(2022, 2027))

### ~~~ create subdir if not exists~~~~~~~~~~~~~~~~~~~~~~~~~~~~
CLIMATOLOGY_DIR.mkdir(parents=True, exist_ok=True)

########################################################################################
### COMPUTE SST CLIMATOLOGY:
########################################################################################

### read sst anomalies:
print(">> read and concatenate SST datasets...")
ds = xr.open_dataset(DATASET /"sst-anom_glorys_1993-2026_dm_1deg.nc")
ds = ds.sel(time=~ds.time.dt.year.isin(TEST_YEARS))

### get sst anomalies:
sst_anom = ds["sst_anom"]

### get mask for nans and replace them:
print(">> get mask for complete nan-timeseries...")
mask = np.any(np.isnan(sst_anom.values), axis=0)
sst_anom = sst_anom.fillna(0)

### group sst by day of year to get climatology statistics:
print(">> compute climatological SST anomalies for each day of year...")
ds_clim_grouped = sst_anom.groupby(ds["time"].dt.dayofyear)

### init climatological sst variables for mean, max (90th percentile) and min (10th percentile):
days_of_year = np.arange(1,367)
shape = len(days_of_year),len(ds["lat"]),len(ds["lon"])
sst_anom_mean = np.empty(shape,dtype=np.float32)
sst_anom_max = np.empty(shape,dtype=np.float32)
sst_anom_min = np.empty(shape,dtype=np.float32)

### loop over all day of years to calculate climatological statistics:
for i,day_of_year in enumerate(tqdm(days_of_year)):
    concat_11day_avg = xr.concat((ds_clim_grouped[doy] for doy in np.arange(day_of_year-6,day_of_year+5,1)%366 +1 ), dim="time")
    ### get climatological mean:
    mean = concat_11day_avg.mean(dim="time")
    sst_anom_mean[i] = np.where(mask==True,np.nan,mean)
    ### get climatological 90th percentile for maximum:
    percentile_90th = concat_11day_avg.chunk(dict(time=-1)).quantile(0.9,dim="time")
    sst_anom_max[i] = np.where(mask==True,np.nan,percentile_90th)
    ### get climatological 10th percentile for minimum:
    percentile_10th = concat_11day_avg.chunk(dict(time=-1)).quantile(0.1,dim="time")
    sst_anom_min[i] = np.where(mask==True,np.nan,percentile_10th)

### save results to netcdf:
print("save climatological SST to netcdf...")
coords = {"day_of_year": np.array(days_of_year,dtype=np.float32), "lat": ds.coords["lat"],"lon": ds.coords["lon"]}
ds_clim_sst = xr.Dataset({
            "sst_anom_mean": xr.DataArray(sst_anom_mean, dims=["day_of_year", "lat", "lon"],coords=coords),
            "sst_anom_max": xr.DataArray(sst_anom_max, dims=["day_of_year", "lat", "lon"],coords=coords),
            "sst_anom_min": xr.DataArray(sst_anom_min, dims=["day_of_year", "lat", "lon"],coords=coords)
            })
ds_clim_sst.to_netcdf(CLIMATOLOGY_DIR / "sst-anom_climatology_glorys_1deg.nc")