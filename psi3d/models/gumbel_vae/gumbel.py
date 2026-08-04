import torch
from taming.models.vqgan import GumbelVQ

def create_gumbel_vae(**kwargs):
    params = kwargs["model"]["params"]
    vae = GumbelVQ(
        ddconfig=params.ddconfig,
        lossconfig=params.lossconfig,
        n_embed=params.n_embed,
        embed_dim=params.embed_dim,
        temperature_scheduler_config=params.temperature_scheduler_config,
    )
    state_dict = torch.load(kwargs["ckpt_path"], map_location="cpu")["state_dict"]
    vae.load_state_dict(state_dict, strict=True)
    return vae
