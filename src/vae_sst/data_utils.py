import numpy as np
import xarray as xr
import torch

from .print_utils import vprint
from .paths import DATA_DIR, SUPPLEMENT_DIR, CLIMATOLOGY_DIR


########################################################################
### NETCDF DATA CLASS:
########################################################################

class NetCDFDataset(torch.utils.data.Dataset):
    def __init__(self, path, varname, device=torch.device("cpu"),verbose=True):
        ### get input parameters:
        self.path = path
        self.varname = varname
        self.device = device
        ### read dataset and netcdf variable:
        self.ds = xr.open_dataset(self.path)
        self.ncvar = self.ds[self.varname]
        ### printout:
        vprint(verbose,f"\033[90mload {self.varname} from NetCDF file: {self.path}\033[0m")

    def __len__(self):
        return len(self.ncvar)

    def __getitem__(self, idx):
        array = np.expand_dims(self.ncvar[idx].values, axis=0)
        return torch.from_numpy(array).to(self.device)

    def get_latlon(self):
        return self.ds["lat"].values, self.ds["lon"].values

    def get_time(self,timevar="time"):
        return self.ds[timevar].values


########################################################################
### LOAD TORCH DATASETS:
########################################################################

def load_full_data(dataset="anom_dataset_sequential",device=torch.device("cpu"),verbose=True):
    return NetCDFDataset(path=DATA_DIR / dataset / f"sst-anom_glorys_1993-2026_dm_1deg.nc", varname="sst_anom", device=device,verbose=verbose)

def load_train_data(dataset="anom_dataset_sequential",device=torch.device("cpu"),verbose=True):
    return NetCDFDataset(path=DATA_DIR / dataset / f"train-data_sst_glorys_dm_1deg.nc", varname="sst_anom", device=device,verbose=verbose)

def load_valid_data(dataset="anom_dataset_sequential",device=torch.device("cpu"),verbose=True):
    return NetCDFDataset(path=DATA_DIR / dataset / f"valid-data_sst_glorys_dm_1deg.nc", varname="sst_anom", device=device,verbose=verbose)

def load_test_data(dataset="anom_dataset_sequential",device=torch.device("cpu"),verbose=True):
    return NetCDFDataset(path=DATA_DIR / dataset / f"test-data_sst_glorys_dm_1deg.nc", varname="sst_anom", device=device,verbose=verbose)


########################################################################
### LOAD XARRAY DATASETS:
########################################################################

def load_xr_dataset(dataset="anom_dataset_sequential",split="full" ,tempres="dm",verbose=True):
    if split=="full":
        filepath = DATA_DIR / dataset / f"sst-anom_glorys_1993-2026_{tempres}_1deg.nc"
    elif split in ["train","valid","test"]:
        if tempres!="dm":
            raise ValueError("'train','valid' or 'test' splits are only available for daily temporal resolution ('dm').")
        filepath = DATA_DIR / dataset / f"{split}-data_sst_glorys_dm_1deg.nc"
    else:
        raise ValueError("dataset split must be 'full','train','valid' or 'test'")
    vprint(verbose,f"\033[90mload {split} dataset from: {filepath}\033[0m")
    return xr.open_dataset(filepath)

def get_latlons(ds):
    return ds["lat"].values,ds["lon"].values

def get_time(ds):
    return ds["time"].values


########################################################################
### LOAD CLIMATOLOGY:
########################################################################

def load_climatology(verbose=True):
    filepath = CLIMATOLOGY_DIR / "sst-anom_climatology_glorys_1deg.nc"
    vprint(verbose,f"\033[90mload sst climatology from: {filepath}\033[0m")
    return xr.open_dataset(filepath)


########################################################################
### LOAD GRIDAREA AND MASKS:
########################################################################

def get_gridarea():
    return xr.open_dataset(SUPPLEMENT_DIR / f"gridarea_1deg.nc")["cell_area"]

def get_mask(region="ocean"):
    return xr.open_dataset(SUPPLEMENT_DIR / f"masks_1deg.nc")[region].values

