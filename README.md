# Code for PSI3D

Paper: **PSI3D: Plug-and-Play 3D Stochastic Inference with Slice-wise Latent Diffusion Prior**. ([arXiv:2512.18367](https://arxiv.org/abs/2512.18367))

Authors: Wenhan Guo, Jinglun Yu, Yaning Wang, Jin U. Kang, Yu Sun

## Getting Started

### 1) Install packages

```bash
conda create -n psi3d python=3.10
conda activate psi3d
pip install -r requirements.txt
```

Install a CUDA-compatible PyTorch build for GPU inference.

### 2) Configure data path

Place your 3D volumetric dataset under `data/`. Update paths or filenames in:

- `configs/data/oct.yaml`
- `configs/model/edm.yaml`
- `configs/vae/gumbel.yaml`

### 3) Training

Train the VQ-VAE with [taming-transformers](https://github.com/CompVis/taming-transformers) using `configs/vae/gumbel.yaml`, then train the latent EDM prior with [NVlabs/edm](https://github.com/NVlabs/edm). Place the trained checkpoints at:

```text
checkpoints/gumbel-vae.ckpt
checkpoints/edm-gumbel.pkl
```

### 4) Inference

Use Slurm commands in `inference.sh` for PSI3D inference. Review the cluster directives and submit it:

```bash
sbatch inference.sh
```

Experiments are configured with [Hydra](https://hydra.cc/).

## Citation

```bibtex
@inproceedings{guo2025psi3d,
  title={{PSI3D}: Plug-and-play 3D stochastic inference with slice-wise latent diffusion prior},
  author={Guo, Wenhan and Yu, Jinglun and Wang, Yaning and Kang, Jin U and Sun, Yu},
  booktitle={2025 59th Asilomar Conference on Signals, Systems, and Computers},
  pages={484--488},
  year={2025},
  organization={IEEE}
}
```

## Acknowledgments

PSI3D adapts components from [PnP-DM](https://github.com/zihuiwu/PnP-DM-public), [EDM](https://github.com/NVlabs/edm), and [taming-transformers](https://github.com/CompVis/taming-transformers).
