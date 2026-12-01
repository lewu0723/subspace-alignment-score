import pandas as pd
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, sys.path[0]+"/../")
from lib.methods import get_projection_matrix_list

def main(argv):
    model_name = argv[0]
    model_path = argv[1]

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto", torch_dtype="auto")
    model.eval()

    subjects = ["cs", "eess", "math", "physics", "q-bio", "stat"]

    for subject in subjects:
        data_path = f"dataset/split/{subject}_train.csv"
        df = pd.read_csv(data_path)
        prompt_list = df["abstract"].tolist()

        projection_matrix_list = get_projection_matrix_list(prompt_list, model, tokenizer)
        torch.save(projection_matrix_list, f"scores/{model_name}/projection_matrix_{subject}.pth")

if __name__ == "__main__":
    main(sys.argv[1:])
