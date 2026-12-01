import pandas as pd
import sys

def main(model_name):
    subjects = ["cs", "eess", "math", "physics", "q-bio", "stat"]
    results = pd.DataFrame(index=subjects, columns=["origin"])
    results.to_csv(f"results/{model_name}/prob_eval.csv")
    results.to_csv(f"results/{model_name}/mrr_eval.csv")
    results.to_csv(f"results/{model_name}/prob_abl.csv")
    results.to_csv(f"results/{model_name}/mrr_abl.csv")

if __name__ == "__main__":
    main(sys.argv[1])
