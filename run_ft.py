import os
import numpy as np
from pathlib import Path

model_name = "llama"
model_path = "../models/Llama-3.1-8B/"
subjects = ["cs", "eess", "math", "physics", "q-bio", "stat"]
top_ratios = np.round(np.linspace(0.02, 0.1, 5), 2)

Path(f"scores/{model_name}").mkdir(parents=True, exist_ok=True)

os.system(f"python3 scripts/get_scores.py {model_name} {model_path}")

Path(f"results/{model_name}").mkdir(parents=True, exist_ok=True)
Path(f"results/{model_name}/vram_info").mkdir(parents=True, exist_ok=True)

os.system(f"python3 scripts/ft_init.py {model_name} {model_path}")

for subject in subjects:
    os.system(f"python3 scripts/ft_full.py {model_name} {model_path} {subject}")
    for ratio in top_ratios:
        os.system(f"python3 scripts/ft_important_params.py {model_name} {model_path} {subject} {ratio}")
    os.system(f"python3 scripts/ft_random_params.py {model_name} {model_path} {subject} 0.1")
