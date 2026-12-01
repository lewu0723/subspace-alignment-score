import pandas as pd
import numpy as np
import random
import sys
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, sys.path[0]+"/../")
from lib.utils import get_prompt
from lib.evaluate import evaluate_seq
from lib.methods import get_sas_seq, get_without_p_seq

def main(argv):
    model_name = argv[0]
    model_path = argv[1]
    subject = argv[2]
    random.seed(42)
    torch.manual_seed(42)

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto", torch_dtype="auto")
    model.eval()

    data_path = f"dataset/split/{subject}_train.csv"
    df = pd.read_csv(data_path)
    text_list = df["abstract"].tolist()
    text_list = random.sample(text_list, 100)

    category_mapping = {
        "cs": "Computer Science",
        "eess": "Electrical Engineering and Systems Science",
        "math": "Mathematics",
        "physics": "Physics",
        "q-bio": "Quantitative Biology",
        "stat": "Statistics"
    }
    category = category_mapping[subject]
    categories = [
        "Computer Science",
        "Electrical Engineering and Systems Science",
        "Mathematics",
        "Physics",
        "Quantitative Biology",
        "Statistics"
    ]
    options = ["A", "B", "C", "D", "E", "F"]
    answer_token_ids = [tokenizer(" A")["input_ids"][-1],
                 tokenizer(" B")["input_ids"][-1],
                 tokenizer(" C")["input_ids"][-1],
                 tokenizer(" D")["input_ids"][-1],
                 tokenizer(" E")["input_ids"][-1],
                 tokenizer(" F")["input_ids"][-1]
                 ]

    prompt_list = []
    for text in text_list:
        random.shuffle(categories)
        prompt, answer = get_prompt(text, category, categories, options)
        prompt_list.append((prompt, answer))

    projection_matrix_list = torch.load(f"scores/{model_name}/projection_matrix_{subject}.pth", weights_only=True)

    random_p_list = []
    for layer_i in range(len(projection_matrix_list)):
        p = projection_matrix_list[layer_i]
        random_p = torch.randn_like(p)
        random_p, _ = torch.linalg.qr(random_p)
        random_p_list.append(random_p)

    prob_ori_list = []
    prob_sas_list = []
    prob_random_p_list = []
    prob_without_p_list = []

    mrr_ori_list = []
    mrr_sas_list = []
    mrr_random_p_list = []
    mrr_without_p_list = []

    for prompt, answer in tqdm(prompt_list):
        target_id = answer_token_ids[ord(answer) - 65]

        prob_ori, mrr_ori = evaluate_seq(prompt, target_id, model, tokenizer)
        prob_ori_list.append(prob_ori)
        mrr_ori_list.append(mrr_ori)

        scores_list = get_sas_seq(prompt, model, tokenizer, projection_matrix_list)
        prob_sas, mrr_sas = evaluate_seq(prompt, target_id, model, tokenizer, scores_list)
        prob_sas_list.append(prob_sas)
        mrr_sas_list.append(mrr_sas)

        scores_list = get_sas_seq(prompt, model, tokenizer, random_p_list)
        prob_random_p, mrr_random_p = evaluate_seq(prompt, target_id, model, tokenizer, scores_list)
        prob_random_p_list.append(prob_random_p)
        mrr_random_p_list.append(mrr_random_p)

        scores_list = get_without_p_seq(prompt, model, tokenizer)
        prob_without_p, mrr_without_p = evaluate_seq(prompt, target_id, model, tokenizer, scores_list)
        prob_without_p_list.append(prob_without_p)
        mrr_without_p_list.append(mrr_without_p)

    results = pd.read_csv(f"results/{model_name}/prob_abl.csv", index_col=0)
    results.loc[subject, "origin"] = round(np.array(prob_ori_list).mean(), 4)
    results.loc[subject, "sas"] = round(np.array(prob_sas_list).mean(), 4)
    results.loc[subject, "random_p"] = round(np.array(prob_random_p_list).mean(), 4)
    results.loc[subject, "without_p"] = round(np.array(prob_without_p_list).mean(), 4)
    results.to_csv(f"results/{model_name}/prob_abl.csv")

    results = pd.read_csv(f"results/{model_name}/mrr_abl.csv", index_col=0)
    results.loc[subject, "origin"] = round(np.array(mrr_ori_list).mean(), 4)
    results.loc[subject, "sas"] = round(np.array(mrr_sas_list).mean(), 4)
    results.loc[subject, "random_p"] = round(np.array(mrr_random_p_list).mean(), 4)
    results.loc[subject, "without_p"] = round(np.array(mrr_without_p_list).mean(), 4)
    results.to_csv(f"results/{model_name}/mrr_abl.csv")

if __name__ == "__main__":
    main(sys.argv[1:])
