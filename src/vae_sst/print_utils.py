import datetime

########################################################################
### VERBOSE PRINT:
########################################################################

def vprint(verbose,msg):
    if verbose:
        print(f"\033[90m ~ {msg}\033[0m")


########################################################################
### CUSTOM PROGRESSBAR:
########################################################################

def progressbar(current,total,barlength=25,unicodeblock="\u2588",percent=True,numbers=True,pretext="",posttext=""):
    fraction = current/total
    bar = "["+unicodeblock*int(fraction*barlength)+" "*int(max(0,barlength-int(fraction*barlength)))+"] "
    percentstr = "({:.1%}) ".format(fraction) if percent else ""
    numbersstr = "{}/{} ".format(current,total) if numbers else ""
    return pretext+bar+percentstr+numbersstr+posttext

def print_progressbar(current,total,**kwargs):
    ### set print ending:
    if (current==total): ending="\n"
    else: ending="\r"
    ## final print command:
    print(progressbar(current,total,**kwargs),end=ending,flush=True)
    return

########################################################################
### VERBOSE PRINT:
########################################################################

def format_time(seconds):
    time_delta = datetime.timedelta(seconds=seconds)
    hours, remainder = divmod(time_delta.seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


########################################################################
### PRINT MODEL AND TRAIN PARAMETERS:
########################################################################

def print_param(name, value):
    print(f"\033[90m{name} : {value}\033[0m")


def print_archparams(config):
    arch = config.architecture
    print_param("name", config.name)
    print_param("latent_dim", arch.latent_dim)
    print_param("activation", arch.activation)
    print_param("dense_dropout", arch.dense_dropout)
    for layer in arch.encoder.conv:
        print_param("encoder.conv", f"{layer.conv_type}, {layer.num_kernels}")
    print_param("encoder.dense", arch.encoder.dense)
    print_param("decoder.dense", arch.decoder.dense)
    for layer in arch.decoder.deconv:
        print_param("decoder.deconv", f"{layer.conv_type}, {layer.num_kernels}")
    print_param("decoder.output", f"{arch.decoder.output.conv_type}, {arch.decoder.output.num_kernels}")


def print_dataparams(config):
    data = config.data
    for key in ["dataset", "masking", "noise"]:
        print_param(key, getattr(data, key))
    if data.masking:
        for key in ["masking_fraction", "mask_size", "num_mask"]:
            print_param(key, getattr(data, key))
    if data.noise:
        for key in ["noise_sigma", "noise_fraction"]:
            print_param(key, getattr(data, key))


def print_klparams(config):
    for key in ["kl_weight", "annealing"]:
        print_param(key, getattr(config.training, key))


def print_trainparams(config):
    for key in ["optimizer", "learning_rate", "batch_size", "epochs", "seed"]:
        print_param(key, getattr(config.training, key))


