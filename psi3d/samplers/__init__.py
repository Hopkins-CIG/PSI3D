from .core.sampler import PSI3DBatchSampler

def get_sampler(config, model, vae, vae_type, operator, noiser, device):
    if config.name != "psi3d_batch":
        raise NameError(f"Sampler {config.name} is not defined.")
    return PSI3DBatchSampler(config, model, vae, vae_type, operator, noiser, device)
