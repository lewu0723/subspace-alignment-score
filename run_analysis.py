import os
from pathlib import Path

model_name = "llama"
model_path = "../models/Llama-3.1-8B/"

Path(f"scores/{model_name}").mkdir(parents=True, exist_ok=True)
Path(f"results/{model_name}").mkdir(parents=True, exist_ok=True)
Path(f"results/{model_name}/mpas_domain").mkdir(parents=True, exist_ok=True)
Path(f"results/{model_name}/mpas_layer").mkdir(parents=True, exist_ok=True)

os.system(f"python3 scripts/get_rs_outputs.py {model_name} {model_path}")
os.system(f"python3 scripts/get_mpas_domain.py {model_name}")
os.system(f"python3 scripts/get_mpas_layer.py {model_name}")
