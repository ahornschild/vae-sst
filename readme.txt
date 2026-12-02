VAE FOR SEA SURFACE TEMPERATURE
===============================

Variational Autoencoder for daily SST anomaly fields (1 degree, 180 x 360).
Each model is defined by one YAML config; training saves the config and
checkpoints to a run folder.


INSTALLATION
------------

   pip install -e .                   # package only
   pip install -e ".[notebooks]"      # with Jupyter and Matplotlib


FOLDER STRUCTURE
----------------

configs/          model configs (one YAML per model)
data/             SST dataset (see data/README.txt)
features/
runs/             training runs (config + checkpoints)
src/vae_sst/      package code
run_training.py   starts a training run

