import os
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from pathlib import Path
import copy

from .model import build_vae
from .data_utils import load_train_data, load_valid_data
from .data_augmentation import add_random_masking, add_gaussian_noise
from .print_utils import (
    print_progressbar,
    format_time,
    print_archparams,
    print_trainparams,
    print_dataparams,
    print_klparams,
)

###############################################################################
### SET RANDOM SEED:
###############################################################################

def set_random_seed(seed_value: int) -> None:
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    torch.cuda.manual_seed(seed_value)

###############################################################################
### LOSS FUNCTION:
###############################################################################

reconstruction_loss_criterion = torch.nn.MSELoss(reduction="mean")

def get_loss(x_in,x_out,kl_div,kl_weight):
    recon_loss = reconstruction_loss_criterion(x_in,x_out)
    kl_loss = torch.mean(kl_div)
    total_loss =  recon_loss + kl_weight*kl_loss
    return total_loss, recon_loss, kl_loss

###############################################################################
### OPTIMIZER SELECTION:
###############################################################################

def get_optimizer(model, optimizer_type, learning_rate, **kwargs):
    if optimizer_type == 'SGD':
        return torch.optim.SGD(model.parameters(), lr=learning_rate, **kwargs)
    elif optimizer_type == 'Adam':
        return torch.optim.Adam(model.parameters(), lr=learning_rate, **kwargs)
    elif optimizer_type == 'Adagrad':
        return torch.optim.Adagrad(model.parameters(), lr=learning_rate, **kwargs)
    elif optimizer_type == 'RMSprop':
        return torch.optim.RMSprop(model.parameters(), lr=learning_rate, **kwargs)
    else:
        raise ValueError('Invalid optimizer specified')

###############################################################################
### GENERALIZED TRACKER FOR LOSS AND AVERAGE LATENTVAR:
###############################################################################

class Tracker:
    def __init__(self,keys,initialization=0.):
        self.keys = keys
        self.initialization = initialization

    def reset(self):
        self.values = {key: copy.deepcopy(self.initialization) for key in self.keys}
        self.num_batches = 0

    def update(self,**batch_values):
        for key,value in batch_values.items():
            self.values[key] += value.cpu().detach().numpy()
        self.num_batches += 1

    def average(self):
        return {key: value/self.num_batches for key,value in self.values.items()}

    def record_epoch(self,saved_values):
        value_per_epoch = self.average()
        for key,value in value_per_epoch.items():
            saved_values[key].append(value.tolist())
        self.reset()

###############################################################################
### SAVE CHECKPOINT:
###############################################################################

def save_checkpoint(path, vae, optimizer, epoch, valid_loss, training_time, history):
    tmp_path = path.with_suffix(".tmp")
    torch.save({
        "epoch": epoch,
        "model_state": vae.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "valid_loss": valid_loss,
        "training_time": training_time,
        **history,
    }, tmp_path)
    os.replace(tmp_path, path)

###############################################################################
### TRAIN MODEL FUNCTION:
###############################################################################

def train_vae(config, run_dir, lvar_tracking=False, kldiv_tracking=False):

    print("")
    print("==================================================")
    print("             VAE Network Training ")
    print("==================================================")
    print("")

    ############################################
    ### set device and random seed:
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    set_random_seed(config.training.seed)

    ### initialize model:
    print("\033[1;35m>>> MODEL INITIALIZATION\033[0m")
    print_archparams(config)
    vae = build_vae(config)
    vae.to(device)
    print("")

    print("\033[1;35m>>> INIT TRAINING SETUP \033[0m")
    print_trainparams(config)
    optimizer = get_optimizer(vae, config.training.optimizer, config.training.learning_rate)
    epochs = config.training.epochs
    batch_size = config.training.batch_size
    print("")

    ### reading datasets:
    print("\033[1;35m>>> GET TRAIN AND VALID DATA\033[0m")
    print_dataparams(config)
    dataset = config.data.dataset
    train_data = load_train_data(dataset=dataset,device=device,verbose=False)
    valid_data = load_valid_data(dataset=dataset,device=device,verbose=False)
    dataloader_train = DataLoader(train_data, batch_size = batch_size, shuffle = True, drop_last=True)
    dataloader_valid = DataLoader(valid_data, batch_size = batch_size, shuffle = False, drop_last=True)
    ### get data augmentation paramters:
    add_masking = config.data.masking
    masking_fraction = config.data.masking_fraction
    mask_size = config.data.mask_size
    num_masks = config.data.num_mask
    add_noise = config.data.noise
    noise_fraction = config.data.noise_fraction
    noise_sigma = config.data.noise_sigma
    print("")

    ### init loss setup:
    print("\033[1;35m>>> INIT LOSS SETUP\033[0m")
    print_klparams(config)
    kl_weight = config.training.kl_weight
    annealing = config.training.annealing
    if annealing != 0:
        current_kl_weight = 0
    else:
        current_kl_weight = kl_weight
    ### init loss tracking:
    loss_types = ["total","recon","kl"]
    loss_tracker = Tracker(loss_types)
    loss_tracker.reset()
    train_losses = {ltype: [] for ltype in loss_types}
    valid_losses = {ltype: [] for ltype in loss_types}
    ### init average latentvar tracking:
    if lvar_tracking:
        print("\033[90minit average latentvar tracking\033[0m")
        lvars = ["mu","sigma"]
        lvar_tracker = Tracker(lvars,initialization = np.zeros(config.architecture.latent_dim))
        lvar_tracker.reset()
        train_lvars = {lvar:[] for lvar in lvars}
        valid_lvars = {lvar:[] for lvar in lvars}
    if kldiv_tracking:
        print("\033[90minit kldiv tracking\033[0m")
        kldiv_tracker = Tracker(["kldiv"])
        kldiv_tracker.reset()
        train_kldivs = {"kldiv":[]}
        valid_kldivs = {"kldiv":[]}
    print("")

    ### collect all histories for saving:
    history = {"train_losses": train_losses, "valid_losses": valid_losses}
    if lvar_tracking:
        history["train_lvars"] = train_lvars
        history["valid_lvars"] = valid_lvars
    if kldiv_tracking:
        history["train_kldivs"] = train_kldivs
        history["valid_kldivs"] = valid_kldivs

    ### init run folder:
    print("\033[1;35m>>> INIT RUN FOLDER\033[0m")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    config.save(run_dir / "config.yaml")
    best_valid_loss = float("inf")
    print(f"\033[90m{run_dir}\033[0m")
    print("")

    ########################################################################
    # START TRAINING:
    ########################################################################

    print("\033[1;97m>>> START TRAINING:\033[0m")
    start_time = time.time()

    for epoch in range(epochs):
        print(f"\033[1;97m EPOCH {epoch+1}/{epochs} \033[0m")
        print("")

        ############### TRAIN: ###############
        vae.train()
        ### init progressbar:
        print_progressbar(0,len(dataloader_train), pretext=" Training:   ",posttext=" Loss: NA")
        ### loop over train data:
        for i,x_clean in enumerate(dataloader_train):
            ### explicitly set the gradients to zero:
            optimizer.zero_grad()
            ### data augmentation:
            x_in = x_clean.clone()
            if add_masking:
                x_in = add_random_masking(x_in,masking_fraction,mask_size,2*mask_size,num_masks)
            if add_noise:
                x_in = add_gaussian_noise(x_in,noise_fraction,noise_sigma)
            ### compute forward output:
            x_out,z_mu,z_sigma,kldiv = vae(x_in)
            ### calculate loss:
            total_loss,recon_loss,kl_loss = get_loss(x_clean,x_out,kldiv,current_kl_weight)
            ### compute gradients of the total loss:
            total_loss.backward()
            ### perform optimization:
            optimizer.step()
            ### track loss:
            loss_tracker.update(total=total_loss,recon=recon_loss,kl=kl_loss)
            ### track average latentvar:
            if lvar_tracking:
                lvar_tracker.update(mu=torch.mean(z_mu,0),sigma=torch.mean(z_sigma,0))
            if kldiv_tracking:
                kldiv_tracker.update(kldiv=torch.mean(kldiv,0))
            ### update progressbar:
            print_progressbar(i+1,len(dataloader_train),pretext=" Training:   ",posttext=" Loss: {:.4f} {:5}".format(total_loss.item(),""))

        ### tracking train loss (and train latentvar) per epoch:
        loss_tracker.record_epoch(train_losses)
        if lvar_tracking:
            lvar_tracker.record_epoch(train_lvars)
        if kldiv_tracking:
            kldiv_tracker.record_epoch(train_kldivs)

        ############### VALID: ###############
        vae.eval()
        ### update progressbar:
        print_progressbar(0,len(dataloader_valid),unicodeblock="\u2592",pretext=" Validation: ",posttext=" Loss: NA")
        ### loop over valid data:
        with torch.no_grad():
            for j,x_in in enumerate(dataloader_valid):
                ### compute network output:
                x_out,z_mu,z_sigma,kldiv = vae(x_in)
                ### calculate the loss:
                total_loss,recon_loss,kl_loss = get_loss(x_in,x_out,kldiv,current_kl_weight)
                ### track loss:
                loss_tracker.update(total=total_loss,recon=recon_loss,kl=kl_loss)
                ### track average latentvar:
                if lvar_tracking:
                    lvar_tracker.update(mu=torch.mean(z_mu,0),sigma=torch.mean(z_sigma,0))
                if kldiv_tracking:
                    kldiv_tracker.update(kldiv=torch.mean(kldiv,0))
                ### update progressbar:
                print_progressbar(j+1,len(dataloader_valid),unicodeblock="\u2592",pretext=" Validation: ",posttext=" Loss: {:.4f} {:5}".format(total_loss.item(),""))

        ### tracking loss (and latentvar) per epoch:
        loss_tracker.record_epoch(valid_losses)
        if lvar_tracking:
            lvar_tracker.record_epoch(valid_lvars)
        if kldiv_tracking:
            kldiv_tracker.record_epoch(valid_kldivs)

        ### save latest and best model:
        valid_loss = valid_losses["recon"][-1] + kl_weight * valid_losses["kl"][-1]
        checkpoint = dict(vae=vae, optimizer=optimizer, epoch=epoch+1, valid_loss=valid_loss,
                          training_time = time.time() - start_time, history=history)
        save_checkpoint(run_dir / "latest.pt", **checkpoint)
        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            save_checkpoint(run_dir / "best.pt", **checkpoint)
            print(f"\033[90m Valid loss {valid_loss:.4f} -> save new best model\033[0m")
        else:
            print(f"\033[90m Valid loss {valid_loss:.4f} (best: {best_valid_loss:.4f})\033[0m")

        ### update kl_weight according to annealing schedule:
        if annealing!=0 and epoch<annealing:
            current_kl_weight += kl_weight/annealing

    ### FINISHED TRAINING:
    total_time = time.time()-start_time
    print("")
    print("Training completed.")
    print(f"\033[90mTotal training time: {format_time(total_time)} (hh:mm:ss)\033[0m")
    print("")
    print("\033[90mdone.\033[0m")
    return
