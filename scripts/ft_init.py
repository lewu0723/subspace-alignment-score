import pandas as pd
import sys
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, sys.path[0]+"/../")
from lib.evaluate import evaluate_ppl

def main(argv):
    model_name = argv[0]
    model_path = argv[1]

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto", torch_dtype="auto")
    model.eval()

    subjects = ["cs", "eess", "math", "physics", "q-bio", "stat"]
    train_results = pd.DataFrame(index=subjects, columns=["origin"])
    test_results = pd.DataFrame(index=subjects, columns=["origin"])

    for subject in subjects:
        train_df = pd.read_csv(f"dataset/split/{subject}_train.csv")
        test_df = pd.read_csv(f"dataset/split/{subject}_test.csv")
        train_texts = train_df["abstract"].tolist()
        test_texts = test_df["abstract"].tolist()

        train_ppl = evaluate_ppl(train_texts, model, tokenizer)
        train_results.loc[subject, "origin"] = round(train_ppl, 4)
        test_ppl = evaluate_ppl(test_texts, model, tokenizer)
        test_results.loc[subject, "origin"] = round(test_ppl, 4)
    
    train_results.to_csv(f"results/{model_name}/train_results.csv")
    test_results.to_csv(f"results/{model_name}/test_results.csv")

if __name__ == "__main__":
    main(sys.argv[1:])
