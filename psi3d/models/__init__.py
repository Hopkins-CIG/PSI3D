from .edm.loader import create_edm
from .gumbel_vae.gumbel import create_gumbel_vae

def get_model(name: str, **kwargs):
    if name == "edm":
        return create_edm(**kwargs)
    if name == "gumbel":
        return create_gumbel_vae(**kwargs)
    raise NameError(f"Model {name} is not defined.")
