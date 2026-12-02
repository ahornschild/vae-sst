import numpy as np
import xarray as xr

ds = xr.open_dataset("glorys_mask_1deg.nc")
lats = ds["lat"].values
lons = ds["lon"].values


##########################################################
# ENTIRE OCEAN:
##########################################################

ocean = np.nan_to_num(ds["mask"].values[0], nan=0)
ocean = ocean.astype(bool)

##########################################################
#  INDIAN OCEAN:
##########################################################

indian_box = np.zeros((180,360))
indian_box[0:120,20:147] = 1

cut = np.ones((180,360))
cut[98:120,99:147] = 0
cut[96:98,100:147] = 0
cut[93:96,101:147] = 0
cut[88:93,102:147] = 0
cut[84:88,105:147] = 0
cut[83,106:147] = 0
cut[82,112:147] = 0
cut[81,114:147] = 0
cut[80,123:147] = 0
cut[79,128:147] = 0
cut[78,132:147] = 0
cut[70:78,134:147] = 0

indian_mask = np.logical_and(ocean, indian_box)
indian_mask = np.logical_and(indian_mask, cut)

##########################################################
#  PACIFIC OCEAN:
##########################################################

pacific_outbox = np.zeros((180,360))
pacific_outbox[0:156,90:290] = 1

cut = np.ones((180,360))
cut[107:156,260:290] = 0
cut[104:107,270:290] = 0
cut[100:104,275:290] = 0
cut[99,277:290] = 0
cut[98,278] = 0
cut[98,282:290] = 0

pacific_mask = np.logical_and(ocean, pacific_outbox)
pacific_mask = np.logical_and(pacific_mask, np.logical_not(indian_mask))
pacific_mask = np.logical_and(pacific_mask, cut)

##########################################################
#  ATLANTIC OCEAN:
##########################################################

atlantic_outbox = np.zeros((180,360))
atlantic_outbox[0:156,260:] = 1
atlantic_outbox[0:156,:20] = 1

cut = np.ones((180,360))
cut[115:137,0:20] = 0
cut[140:156,12:20] = 0
cut[140:150,9:12] = 0
cut[140:156,260:290] = 0
cut[145:154,290:295] = 0

atlantic_mask = np.logical_and(ocean, atlantic_outbox)
atlantic_mask = np.logical_and(atlantic_mask, np.logical_not(indian_mask))
atlantic_mask = np.logical_and(atlantic_mask, np.logical_not(pacific_mask))
atlantic_mask = np.logical_and(atlantic_mask, cut)

##########################################################
#  NORTH AND SOUTH:
##########################################################

north = np.zeros((180,360))
north[90:,:] = 1
south = np.zeros((180,360))
south[0:90,:] = 1

north_atlantic_mask = np.logical_and(atlantic_mask, north)
south_atlantic_mask = np.logical_and(atlantic_mask, south)

north_pacific_mask = np.logical_and(pacific_mask, north)
south_pacific_mask = np.logical_and(pacific_mask, south)

##########################################################
#  SAVE BASIN MASKS:
##########################################################

dims = ["lat","lon"]
coords = {dim:ds[dim] for dim in dims}

new_ds = xr.Dataset({
    "ocean": (dims,ocean),
    "indian": (dims,indian_mask),
    "pacific": (dims,pacific_mask),
    "atlantic": (dims,atlantic_mask),
    "north_atlantic": (dims,north_atlantic_mask),
    "south_atlantic": (dims,south_atlantic_mask),
    "north_pacific": (dims,north_pacific_mask),
    "south_pacific": (dims,south_pacific_mask)
    },
    coords=coords)

new_ds.to_netcdf("masks_1deg.nc")