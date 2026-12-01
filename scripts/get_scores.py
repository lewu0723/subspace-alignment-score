import pandas as pd
import sys
import pickle
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, sys.path[0]+"/../")
from lib.methods import get_sas_list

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

        scores_list = get_sas_list(prompt_list, model, tokenizer)
        with open(f"scores/{model_name}/scores_list_{subject}.pkl", "wb") as f:
            pickle.dump(scores_list, f)

if __name__ == "__main__":
    main(sys.argv[1:])
