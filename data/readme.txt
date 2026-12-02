SST DATASET FOR VAE (GLORYS, 1993-2026)
=======================================

Daily SST fields (GLORYS12, thetao, first depth layer) are downloaded,
remapped to 1 degree, converted to anomalies and split into train/valid/test.

All scripts are run from this folder (data/).


FOLDER STRUCTURE
----------------

raw/                       original data from Copernicus Marine (1/12 degree)
remapped/                  remapped to 1 degree (grid: 1deg.txt)
anom_dataset_sequential/   reference, anomalies and splits (valid -> train -> test)
climatology/               climatology
supplement/                supplementary files


WORKFLOW
--------

1) Download raw data

   python download_raw_data.py 1993              # SST (default)

   Requires a Copernicus Marine account (copernicusmarine login).


2) Remap to 1 degree

   ./remap.sh 1deg 1993


3) Build anomalies and splits

   python build_dataset.py

   The split method is set in the script via SPLIT_METHOD:
     e.g. "sequential"  valid 1993-1997, train 1998-2021, test 2022-2026
     or   "mixed"       5 random valid years from 1993-2021, test 2022-2026

   The reference (temporal mean) is computed over the train years.
   Output is written to anom_dataset_<SPLIT_METHOD>/.


4) Compute climatology

   python compute_climatology.py (using anom_dataset_sequential)


5) Weekly and monthly means

   ./resample_time.sh anom_dataset_sequential


NOTES
-----

- 2026 only contains data until 27 October 2026.
- Land points are set to 0 in the reference and the anomalies.
- File names: dm = daily mean, wm = weekly mean, mm = monthly mean.
