import os
from pathlib import Path

model_name = "llama"
model_path = "../models/Llama-3.1-8B/"
subjects = ["cs", "eess", "math", "physics", "q-bio", "stat"]

Path(f"scores/{model_name}").mkdir(parents=True, exist_ok=True)
Path(f"results/{model_name}").mkdir(parents=True, exist_ok=True)

os.system(f"python3 scripts/localization_init.py {model_name}")
os.system(f"python3 scripts/localization_pre_cal.py {model_name} {model_path}")

for subject in subjects:
    print(f"Running with subject: {subject}")
    os.system(f"python3 scripts/localization_eval.py {model_name} {model_path} {subject}")
    os.system(f"python3 scripts/localization_abl.py {model_name} {model_path} {subject}")
