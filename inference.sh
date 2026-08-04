#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --output=slurm-%j.out

torchrun posterior_sample.py \
    +results_dir=results \
    +data=oct +task=oct_super_resolution \
    +model=edm +vae=gumbel \
    +sampler=sde sampler.batch_size=16 \
    +tv=tv tv.use_tv=generator \
    sampler.tv_rho_start=5.0 sampler.tv_rho_min=2.0 sampler.tv_rho_exp=0.9 \
    gpu=0
