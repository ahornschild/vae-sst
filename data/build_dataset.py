
import random
import xarray as xr
from vae_sst.paths import DATA_DIR

### CHOOSE SPLIT METHOD:
SPLIT_METHOD = "sequential"


### ~~~ SELECT TEST YEARS: ~~
FULL_PERIOD = list(range(1993, 2027))
TEST_YEARS  = [2022,2023,2024,2025,2026]
N_VALID = 5

### ~~~ SELECT VALID YEARS: ~~~
if SPLIT_METHOD=="sequential":
    VALID_YEARS = FULL_PERIOD[:N_VALID]
elif SPLIT_METHOD=="mixed":
    random_years  = [y for y in FULL_PERIOD if y not in TEST_YEARS]
    VALID_YEARS = sorted(random.sample(random_years, N_VALID))
else:
    raise ValueError(f"Unknown SPLIT METHOD: {SPLIT_METHOD}")

### ~~~ SELECT TRAIN YEARS: ~~~
TRAIN_YEARS = [year for year in FULL_PERIOD if year not in VALID_YEARS + TEST_YEARS]

### ~~~ DATASET DIR: ~~~
DATASET_DIR = DATA_DIR / f"anom_dataset_{SPLIT_METHOD}"
DATASET_DIR.mkdir(parents=True, exist_ok=True)

###############################################################
### READ MULTIPLE NETCDF FILES:
###############################################################

def read_dataset(list_of_ncfiles):
    ds = xr.open_mfdataset(list_of_ncfiles, combine="by_coords")
    if "depth" in ds.dims:
        ds = ds.isel(depth=0).drop_vars("depth")
    return ds


###############################################################
### ANOMALY REFERENCE (over train period):
###############################################################

REFERENCE_YEARS = TRAIN_YEARS

print(f">> compute reference sst...")
ds = read_dataset([f"remapped/sst_glorys_{year}_1deg.nc" for year in REFERENCE_YEARS])
reference = ds["thetao"].mean("time").compute()

ds_ref = xr.Dataset({f"sst_ref": reference})
ds_ref = ds_ref.fillna(0)

ds_ref.attrs["reference_period"] = f"{min(REFERENCE_YEARS)}-{max(REFERENCE_YEARS)}"
ds_ref.attrs["reference_years"] = ", ".join(str(y) for y in REFERENCE_YEARS)
ds_ref.attrs["description"] = "temporal mean over the reference years"
ds_ref[f"sst_ref"].attrs["units"] = ds["thetao"].attrs.get("units", "")

ds_ref.to_netcdf(DATASET_DIR / f"sst-reference_glorys_dm_1deg.nc","w")


###############################################################
### FULL PERIOD:
###############################################################

print(f">> compute sst anomalies...")
ds = read_dataset([f"remapped/sst_glorys_{year}_1deg.nc" for year in FULL_PERIOD])
ds_full = xr.Dataset({f"sst_anom": ds["thetao"] - reference})
ds_full = ds_full.fillna(0)
ds_full.to_netcdf(DATASET_DIR / f"sst-anom_glorys_{min(FULL_PERIOD)}-{max(FULL_PERIOD)}_dm_1deg.nc","w")


###############################################################
### VALID,TRAIN & TEST DATA:
###############################################################

ds_full = ds_full.load()

for name,period in zip(["valid","train","test"],[VALID_YEARS,TRAIN_YEARS,TEST_YEARS]):
    print(f">> build {name}-dataset...")
    ds_split = ds_full.sel(time=ds_full.time.dt.year.isin(period))
    ds_split.attrs["years"] = ", ".join(str(year) for year in period)
    ds_split.to_netcdf(DATASET_DIR / f"{name}-data_sst_glorys_dm_1deg.nc", "w")
