#!/bin/bash

DATASET="$1"
cdo timselmean,7 "$DATASET/sst-anom_glorys_1993-2026_dm_1deg.nc" "$DATASET/sst-anom_glorys_1993-2026_wm_1deg.nc"
cdo monmean "$DATASET/sst-anom_glorys_1993-2026_dm_1deg.nc" "$DATASET/sst-anom_glorys_1993-2026_mm_1deg.nc"
