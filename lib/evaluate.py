import torch
import math
from tqdm import tqdm


def evaluate_ppl(dataset, model, tokenizer, batch_size=32):
    total_loss = 0.0
    total_tokens = 0
    loss_fct = torch.nn.CrossEntropyLoss(reduction="none")

    for i in tqdm(range(0, len(dataset), batch_size)):
        prompts = dataset[i : min(i + batch_size, len(dataset))]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to("cuda")

        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits

            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = inputs.input_ids[..., 1:].contiguous()
            shift_attention = inputs.attention_mask[..., 1:].contiguous()

            token_loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            ).view(shift_labels.size())

            token_loss = token_loss * shift_attention
            total_loss += token_loss.sum().item()
            total_tokens += shift_attention.sum().item()

    ppl = math.exp(total_loss / total_tokens)
    print(f"Final Perplexity: {ppl:.2f}")

    return ppl


def evaluate_seq(prompt, target_id, model, tokenizer, scores_list=None):
    layer_num = model.config.num_hidden_layers

    weight_temp_list = []
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to("cuda")

    with torch.no_grad():
        if scores_list is not None:
            for layer_i in range(layer_num):
                mask_list = scores_list[layer_i].argsort()[::-1][:1].copy()
                weight_temp_list.append(model.model.layers[layer_i].mlp.down_proj.weight[:, mask_list].clone())
                model.model.layers[layer_i].mlp.down_proj.weight[:, mask_list] = 0

        outputs = model(**inputs)
        logits = outputs.logits

        last_logits = logits[0, -1]
        probs = torch.softmax(last_logits, dim=-1)
        target_prob = probs[target_id].item()

        sorted_indices = torch.argsort(probs, descending=True)
        rank = torch.where(sorted_indices == target_id)[0].item() + 1
        mrr = 1.0 / rank

        if scores_list is not None:
            for layer_i in range(layer_num):
                mask_list = scores_list[layer_i].argsort()[::-1][:1].copy()
                model.model.layers[layer_i].mlp.down_proj.weight[:, mask_list] = weight_temp_list[layer_i]

    return target_prob, mrr
