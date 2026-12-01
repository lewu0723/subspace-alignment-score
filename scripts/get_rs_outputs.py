import pandas as pd
import torch
import sys
from sklearn.model_selection import train_test_split
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, sys.path[0]+"/../")
from lib.methods import get_rs_outputs_list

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
        data_path = f"dataset/split/{subject}.csv"
        df = pd.read_csv(data_path)
        df_0, df_1 = train_test_split(df, test_size=0.5, random_state=42)

        prompt_list_0 = df_0["abstract"].tolist()
        prompt_list_1 = df_1["abstract"].tolist()
        rs_output_list_0 = get_rs_outputs_list(prompt_list_0, model, tokenizer)
        rs_output_list_1 = get_rs_outputs_list(prompt_list_1, model, tokenizer)
        torch.save(rs_output_list_0, f"scores/{model_name}/rs_outputs_{subject}_0.pth")
        torch.save(rs_output_list_1, f"scores/{model_name}/rs_outputs_{subject}_1.pth")

if __name__ == "__main__":
    main(sys.argv[1:])
