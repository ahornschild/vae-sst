from dataclasses import dataclass, asdict
from pathlib import Path

import torch
import yaml

from .vaelib import Encoder, Decoder, VariationalAutoencoder


###############################################################################
### CONFIG DATA CLASSES:
###############################################################################

### ~~~ ARCHITECTURE ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
@dataclass
class ConvLayer:
    conv_type: str
    num_kernels: int
    batchnorm: bool = True

@dataclass
class EncoderConfig:
    conv: list
    dense: list
    def __post_init__(self):
        self.conv = [ConvLayer(**l) for l in self.conv]

@dataclass
class DecoderConfig:
    dense: list
    deconv: list
    output: ConvLayer
    def __post_init__(self):
        self.deconv = [ConvLayer(**l) for l in self.deconv]
        self.output = ConvLayer(**self.output)

@dataclass
class ArchConfig:
    latent_dim: int
    encoder: EncoderConfig
    decoder: DecoderConfig
    activation: str = "silu"
    dense_dropout: bool = False
    input_dim: tuple = (1, 180, 360)
    def __post_init__(self):
        self.encoder = EncoderConfig(**self.encoder)
        self.decoder = DecoderConfig(**self.decoder)
        self.input_dim = tuple(self.input_dim)


### ~~~ TRAINING ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

@dataclass
class TrainConfig:
    seed: int = 12345
    kl_weight: float = 0.01
    annealing: int = 0
    optimizer: str = "Adam"
    learning_rate: float = 1e-3
    batch_size: int = 128
    epochs: int = 200


### ~~~ DATA ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

@dataclass
class DataConfig:
    dataset: str = "anom_dataset_sequential"
    masking: bool = False
    masking_fraction: float = 0.5
    mask_size: int = 20
    num_mask: int = 5
    noise: bool = False
    noise_sigma: float = 0.1
    noise_fraction: float = 0.25


### ~~~ MODEL CONFIG ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

@dataclass
class ModelConfig:
    name: str
    architecture: ArchConfig
    training: TrainConfig
    data: DataConfig

    def save(self, path):
        with open(path, "w") as f:
            yaml.safe_dump(asdict(self), f, sort_keys=False)

###############################################################################
### LOAD CONFIG:
###############################################################################

def load_config(path):
    path = Path(path)
    with open(path) as f:
        raw = yaml.safe_load(f)
    return ModelConfig(
        name=raw.get("name", path.stem),
        architecture=ArchConfig(**raw["architecture"]),
        training=TrainConfig(**(raw.get("training") or {})),
        data=DataConfig(**(raw.get("data") or {})),
    )


###############################################################################
### CONV TYPES:
###############################################################################

### Shared Convolution/deconvolution types:
CONV_TYPES = {
    ### size remains the same (H x W unchanged):
    "conv3x3":     dict(kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
    "conv5x5":     dict(kernel_size=(5, 5), stride=(1, 1), padding=(2, 2)),
    ### scaling down/up by a factor (H and W divided/multiplied by 2 or 3):
    "strided_2x2": dict(kernel_size=(2, 2), stride=(2, 2), padding=(0, 0)),
    "strided_3x3": dict(kernel_size=(3, 3), stride=(3, 3), padding=(0, 0)),
    ### size changes differently for W and H (W divided by 2 or 3, H reduced by 1 or 2):
    "squeeze_w2":  dict(kernel_size=(2, 2), stride=(1, 2), padding=(0, 0)),
    "squeeze_w3":  dict(kernel_size=(3, 3), stride=(1, 3), padding=(0, 1)),
}
### Encoder:
ENCODER_CONV_TYPES = {
    **CONV_TYPES,
    ### scaling down by pooling:
    "maxpool_2x2": dict(CONV_TYPES["conv3x3"], pooling="MaxPool", pooling_kernel=(2, 2)),
    "maxpool_3x3": dict(CONV_TYPES["conv3x3"], pooling="MaxPool", pooling_kernel=(3, 3)),
    "avgpool_2x2": dict(CONV_TYPES["conv3x3"], pooling="AvgPool", pooling_kernel=(2, 2)),
    "avgpool_3x3": dict(CONV_TYPES["conv3x3"], pooling="AvgPool", pooling_kernel=(3, 3)),
}

### Decoder:
DECODER_CONV_TYPES = {
    **CONV_TYPES,
    ### scaling up by upsampling:
    "nearest_2x2":  dict(CONV_TYPES["conv3x3"], use_upsample=True, upsample_mode="nearest",  upsample_factor=(2, 2)),
    "nearest_3x3":  dict(CONV_TYPES["conv3x3"], use_upsample=True, upsample_mode="nearest",  upsample_factor=(3, 3)),
    "bilinear_2x2": dict(CONV_TYPES["conv3x3"], use_upsample=True, upsample_mode="bilinear", upsample_factor=(2, 2)),
    "bilinear_3x3": dict(CONV_TYPES["conv3x3"], use_upsample=True, upsample_mode="bilinear", upsample_factor=(3, 3)),
    ### overlapping transposed convolution:
    "overlap_2x2":  dict(kernel_size=(4, 4), stride=(2, 2), padding=(1, 1), dilation=(1, 1)),
    "overlap_3x3":  dict(kernel_size=(5, 5), stride=(3, 3), padding=(1, 1), dilation=(1, 1)),
}


###############################################################################
### BUILD MODEL:
###############################################################################

def build_vae(config):
    arch = config.architecture
    encoder_cfg = arch.encoder
    decoder_cfg = arch.decoder

    dense_block_kwargs = dict(activation=arch.activation, use_dropout=arch.dense_dropout)

    ### ENCODER ###############################################################
    conv_layers, conv_kwargs = [], []
    for layer in encoder_cfg.conv:
        conv_layers.append(layer.num_kernels)
        conv_kwargs.append(dict(activation=arch.activation,
                                use_batchnorm=layer.batchnorm,
                                **ENCODER_CONV_TYPES[layer.conv_type]))

    encoder = Encoder(arch.input_dim, arch.latent_dim, conv_layers, encoder_cfg.dense,
                    conv_kwargs=conv_kwargs,
                    dense_kwargs= [dense_block_kwargs.copy() for _ in encoder_cfg.dense])

    ### DECODER ###############################################################
    deconv_layers, deconv_kwargs = [], []
    for layer in [*decoder_cfg.deconv, decoder_cfg.output]:
        deconv_layers.append(layer.num_kernels)
        deconv_kwargs.append(dict(activation=arch.activation,
                                use_batchnorm=layer.batchnorm,
                                **DECODER_CONV_TYPES[layer.conv_type]))
    deconv_kwargs[-1]["activation"] = "identity"

    decoder = Decoder(arch.latent_dim, encoder.intermediate_dim, decoder_cfg.dense, deconv_layers,
                    invlatent_kwargs=dict(activation=arch.activation, use_batchnorm=True, use_dropout=False),
                    dense_kwargs=[dense_block_kwargs.copy() for _ in decoder_cfg.dense],
                    deconv_kwargs=deconv_kwargs)

    return VariationalAutoencoder(encoder, decoder)


###############################################################################
### NUMBER OF PARAMTERS:
###############################################################################

def count_parameters(config):
    vae = build_vae(config)
    return sum(param.numel() for param in vae.parameters())

def print_number_of_params(config):
    print(f"Number of parameters: {count_parameters(config):,}")


###############################################################################
### LOAD MODEL:
###############################################################################

def load_model(run_dir, checkpoint="best", device=torch.device("cpu")):
    run_dir = Path(run_dir)
    config = load_config(run_dir / "config.yaml")
    vae = build_vae(config)
    ckpt = torch.load(run_dir / f"{checkpoint}.pt", map_location=device)
    vae.load_state_dict(ckpt["model_state"])
    vae.to(device)
    vae.eval()
    return vae, config, ckpt