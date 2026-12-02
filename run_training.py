import argparse
from pathlib import Path

from vae_sst.model import load_config
from vae_sst.train import train_vae

### Parse script arguments:
parser = argparse.ArgumentParser()
parser.add_argument("config_path", type=str)
parser.add_argument("-o", "--run_dir", type=str, default=None)
args = parser.parse_args()

### Load config from yaml:
config = load_config(args.config_path)

### Set and check run_dir:
run_dir = Path(args.run_dir) if args.run_dir else Path("runs") / config.name
if run_dir.exists():
    raise FileExistsError(f"{run_dir} already exists!")

### Train VAE:
train_vae(config,run_dir,lvar_tracking=True,kldiv_tracking=True)