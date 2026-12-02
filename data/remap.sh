#!/usr/bin/env bash

res=$1
year=$2

grid="${res}.txt"
in="raw/sst_glorys_${year}_0p083deg.nc"
out="remapped/sst_glorys_${year}_${res}.nc"

cdo remapcon,"$grid" "$in" "$out"

echo "Finished: $out"
