import pandas as pd
import os
import sys
import shutil
import pickle
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, sys.path[0]+"/../")
from lib.ft import split_mlp, merge_mlp, get_ft_dataset, ft_train
from lib.evaluate import evaluate_ppl

def main(argv):
    # get parameters
    model_name = argv[0]
    model_path = argv[1]
    ft_subject = argv[2]
    top_ratio = float(argv[3])

    output_path = f"results/{model_name}/ft_sas_{ft_subject}_{int(top_ratio * 100)}"
    os.makedirs(output_path, exist_ok=True)

    # load model
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto", torch_dtype="auto")

    layer_num = model.config.num_hidden_layers
    intermediate_size = model.config.intermediate_size

    # get train_idx & freeze_idx
    top_num = int(top_ratio * intermediate_size)

    with open(f'scores/{model_name}/scores_list_{ft_subject}.pkl', 'rb') as f:
        scores_list = pickle.load(f)

    train_idx_list = []
    freeze_idx_list = []
    for layer_i in range(layer_num):
        sorted_idx = scores_list[layer_i].argsort()[::-1].tolist()
        train_idx_list.append(sorted_idx[:top_num])
        freeze_idx_list.append(sorted_idx[top_num:])

    # split mlp
    split_mlp(model, train_idx_list, freeze_idx_list)
    torch.cuda.empty_cache()

    # load train & val dataset
    train_df = pd.read_csv(f"dataset/split/{ft_subject}_train.csv")
    val_df = pd.read_csv(f"dataset/split/{ft_subject}_val.csv")
    train_texts = train_df["abstract"].tolist()
    val_texts = val_df["abstract"].tolist()

    train_dataset, val_dataset = get_ft_dataset(train_texts, val_texts, tokenizer)

    # ft
    ft_train(
        train_dataset, val_dataset, model, tokenizer, output_path, plot=True, 
        num_train_epochs=2, train_batch_size=64, val_batch_size=16, 
        learning_rate=5e-6, weight_decay=0.1, warmup_ratio=0.1, 
        logging_steps=5, eval_steps=20, seed=42
        )

    # merge mlp & save model
    merge_mlp(model)

    for name in os.listdir(f"{output_path}/model"):
        path = os.path.join(f"{output_path}/model", name)
        if name.startswith("checkpoint-") and os.path.isdir(path):
            shutil.rmtree(path)

    # model.save_pretrained(f"{output_path}/model", safe_serialization=True)
    # tokenizer.save_pretrained(f"{output_path}/model")

    shutil.copy(f"{output_path}/vram_log.csv", f"results/{model_name}/vram_info/ft_sas_{ft_subject}_{int(top_ratio * 100)}.csv")
    
    # load test dataset and evaluate train and test
    model.eval()
    test_df = pd.read_csv(f"dataset/split/{ft_subject}_test.csv")
    test_texts = test_df["abstract"].tolist()

    train_ppl = evaluate_ppl(train_texts, model, tokenizer)
    test_ppl = evaluate_ppl(test_texts, model, tokenizer)

    train_results = pd.read_csv(f"results/{model_name}/train_results.csv", index_col=0)
    train_results.loc[ft_subject, f"ft_sas_{int(top_ratio * 100)}%"] = round(train_ppl, 4)
    train_results.to_csv(f"results/{model_name}/train_results.csv")

    test_results = pd.read_csv(f"results/{model_name}/test_results.csv", index_col=0)
    test_results.loc[ft_subject, f"ft_sas_{int(top_ratio * 100)}%"] = round(test_ppl, 4)
    test_results.to_csv(f"results/{model_name}/test_results.csv")

if __name__ == "__main__":
    main(sys.argv[1:])
