import torch
from tqdm import tqdm
from lib.utils import *


def get_layer_sas(layer_output, coefficient_mean, value_vectors):
    projection_matrix = get_projection_matrix(layer_output)

    value_vectors_scaled = coefficient_mean * value_vectors
    value_vectors_projected = projection_matrix.T @ value_vectors_scaled
    sas = torch.norm(value_vectors_projected, dim=0)

    return sas.cpu().numpy()


def get_sas_list(dataset, model, tokenizer, batch_size=32):
    layer_num = model.config.num_hidden_layers

    layer_output_list = [[] for _ in range(layer_num)]
    coefficient_scores_list = [[] for _ in range(layer_num)]
    mask = [None]

    hooks = []
    for layer_i, layer in enumerate(model.model.layers):
        hooks.append(layer.mlp.down_proj.register_forward_hook(
            get_input_mean_hook(layer_i, coefficient_scores_list, mask)
            ))
        hooks.append(layer.register_forward_hook(
            get_output_mean_hook(layer_i, layer_output_list, mask)
            ))

    for i in tqdm(range(0, len(dataset), batch_size)):
        prompts = dataset[i : min(i + batch_size, len(dataset))]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to("cuda")
        mask[0] = inputs.attention_mask

        with torch.no_grad():
            model(**inputs)

    scores_list = []
    for layer_i in range(layer_num):
        layer_output = torch.cat(layer_output_list[layer_i], dim=0)
        coefficient_scores = torch.cat(coefficient_scores_list[layer_i], dim=0)
        coefficient_mean = torch.mean(coefficient_scores.abs(), dim=0)
        value_vectors = get_down_proj_matrix(model, layer_i).float()
        sas = get_layer_sas(layer_output, coefficient_mean, value_vectors)
        scores_list.append(sas)

    for hook in hooks:
        hook.remove()

    return scores_list


def get_rs_outputs_list(dataset, model, tokenizer, batch_size=32):
    layer_num = model.config.num_hidden_layers

    layer_output_list = [[] for _ in range(layer_num)]
    mask = [None]

    hooks = []
    for layer_i, layer in enumerate(model.model.layers):
        hooks.append(layer.register_forward_hook(
            get_output_mean_hook(layer_i, layer_output_list, mask)
            ))

    for i in tqdm(range(0, len(dataset), batch_size)):
        prompts = dataset[i : min(i + batch_size, len(dataset))]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to("cuda")
        mask[0] = inputs.attention_mask

        with torch.no_grad():
            model(**inputs)

    for layer_i in range(layer_num):
        layer_output = torch.cat(layer_output_list[layer_i], dim=0)
        layer_output_list[layer_i] = layer_output

    for hook in hooks:
        hook.remove()

    return layer_output_list


def get_projection_matrix_list(dataset, model, tokenizer, batch_size=32):
    layer_num = model.config.num_hidden_layers

    layer_output_list = [[] for _ in range(layer_num)]
    mask = [None]

    hooks = []
    for layer_i, layer in enumerate(model.model.layers):
        hooks.append(layer.register_forward_hook(
            get_output_mean_hook(layer_i, layer_output_list, mask)
            ))

    for i in tqdm(range(0, len(dataset), batch_size)):
        prompts = dataset[i : min(i + batch_size, len(dataset))]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to("cuda")
        mask[0] = inputs.attention_mask

        with torch.no_grad():
            model(**inputs)

    projection_matrix_list = []
    for layer_i in range(layer_num):
        layer_output = torch.cat(layer_output_list[layer_i], dim=0)
        projection_matrix = get_projection_matrix(layer_output)
        projection_matrix_list.append(projection_matrix)

    for hook in hooks:
        hook.remove()

    return projection_matrix_list


def get_sas_seq(prompt, model, tokenizer, projection_matrix_list):
    layer_num = model.config.num_hidden_layers

    coefficient_scores_list = [[] for _ in range(layer_num)]
    mask = [None]

    hooks = []
    for layer_i, layer in enumerate(model.model.layers):
        hooks.append(layer.mlp.down_proj.register_forward_hook(
            get_input_mean_hook(layer_i, coefficient_scores_list, mask)
            ))
        
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to("cuda")
    mask[0] = inputs.attention_mask

    with torch.no_grad():
        model(**inputs)

    scores_list = []
    for layer_i in range(layer_num):
        coefficient_scores = coefficient_scores_list[layer_i][0]
        value_vectors = get_down_proj_matrix(model, layer_i).float()
        projection_matrix = projection_matrix_list[layer_i]

        value_vectors_scaled = coefficient_scores * value_vectors
        value_vectors_projected = projection_matrix.T @ value_vectors_scaled
        sas = torch.norm(value_vectors_projected, dim=0)
        
        scores_list.append(sas.cpu().numpy())

    for hook in hooks:
        hook.remove()

    return scores_list


def get_suc_seq(prompt, model, tokenizer):
    layer_num = model.config.num_hidden_layers

    coefficient_scores_list = [[] for _ in range(layer_num)]
    last_token_position = [None]

    hooks = []
    for layer_i, layer in enumerate(model.model.layers):
        hooks.append(layer.mlp.down_proj.register_forward_hook(
            get_input_last_hook(layer_i, coefficient_scores_list, last_token_position)
            ))
        
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to("cuda")
    last_token_position[0] = inputs.attention_mask.sum(dim=1) - 1

    with torch.no_grad():
        model(**inputs)

    scores_list = []
    for layer_i in range(layer_num):
        coefficient_scores = coefficient_scores_list[layer_i][0].reshape(-1).float()
        value_vectors = get_down_proj_matrix(model, layer_i).float()

        sub_contribution = coefficient_scores.abs() * value_vectors.norm(dim=0)
        sum_contribution = sub_contribution.sum(dim=-1, keepdim=True)
        subupdate_scores = sub_contribution / sum_contribution

        scores_list.append(subupdate_scores.cpu().numpy())

    for hook in hooks:
        hook.remove()

    return scores_list


def get_lpi_layer(residual_output, coefficient_scores, value_vectors, norm_weight, unembedding_weight, final_var, tar):
    origin_prob_log = torch.log(get_prob(residual_output.reshape(-1), final_var, norm_weight, unembedding_weight)[tar])

    ffn_subvalues = (coefficient_scores * value_vectors).T  # shape: (intermediate_size, hidden_size)
    ffn_subvalues_plus = ffn_subvalues + residual_output  # shape: (intermediate_size, hidden_size)
    ffn_subvalues_probs = get_prob(ffn_subvalues_plus, final_var, norm_weight, unembedding_weight)
    ffn_subvalues_probs = ffn_subvalues_probs[:, tar]  # shape: (intermediate_size, )
    ffn_subvalues_probs_log = torch.log(ffn_subvalues_probs)
    ffn_subvalues_probs_log_increase = ffn_subvalues_probs_log - origin_prob_log  # shape: (intermediate_size, )
    
    return ffn_subvalues_probs_log_increase


def get_lpi_seq(prompt, answer, model, tokenizer):
    layer_num = model.config.num_hidden_layers

    residual_output_list = [[] for _ in range(layer_num)]
    coefficient_scores_list = [[] for _ in range(layer_num)]
    last_layer_output = [[]]
    last_token_position = [None]

    hooks = []
    for layer_i, layer in enumerate(model.model.layers):
        if model.config.model_type == "olmo3":
            hooks.append(layer.mlp.register_forward_hook(
                get_input_last_hook(layer_i, residual_output_list, last_token_position)
                ))
        else:
            hooks.append(layer.post_attention_layernorm.register_forward_hook(
                get_input_last_hook(layer_i, residual_output_list, last_token_position)
                ))
        hooks.append(layer.mlp.down_proj.register_forward_hook(
            get_input_last_hook(layer_i, coefficient_scores_list, last_token_position)
            ))
    hooks.append(model.model.layers[-1].register_forward_hook(
        get_output_last_hook(0, last_layer_output, last_token_position)
        ))
    
    norm_weight = model.model.norm.weight.detach().float()
    unembedding_weight = model.lm_head.weight.detach().float()

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to("cuda")
    last_token_position[0] = inputs.attention_mask.sum(dim=1) - 1
    target_token_id = tokenizer(" " + answer)["input_ids"][-1]

    with torch.no_grad():
        model(**inputs)
    
    scores_list = []
    final_var = last_layer_output[0][0].pow(2).mean()
    for layer_i in range(layer_num):
        value_vectors = get_down_proj_matrix(model, layer_i).float()  # shape: (hidden_size, intermediate_size)
        attr_scores = get_lpi_layer(
            residual_output_list[layer_i][0].float(), 
            coefficient_scores_list[layer_i][0].float(), 
            value_vectors, 
            norm_weight, 
            unembedding_weight, 
            final_var, 
            target_token_id
            )
        scores_list.append(attr_scores.cpu().numpy())
        
    for hook in hooks:
        hook.remove()

    return scores_list


def get_culnig_seq(prompt, answer, model, tokenizer):
    layer_num = model.config.num_hidden_layers
    
    activations = {}
    
    hooks = []
    for layer_i, layer in enumerate(model.model.layers):
        hooks.append(layer.mlp.gate_proj.register_forward_hook(
            get_output_grad_hook(layer_i, activations)
        ))
    
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to("cuda")
    target_token_id = tokenizer(" " + answer)["input_ids"][-1]
    
    model.train()
    model.zero_grad()
    output = model(**inputs)
    logits = output.logits[:, -1, :]
    probs = torch.softmax(logits, dim=-1)
    target_prob = probs[0, target_token_id]
    target_prob.backward()
    model.eval()
    
    scores_list = []
    for layer_i in range(layer_num):
        activation = activations[layer_i]
        grads = activation.grad
        scores = (activation * grads).detach()[0]
        max_scores, _ = torch.max(scores, dim=0)
        scores_list.append(max_scores.float().cpu().numpy())
    
    for hook in hooks:
        hook.remove()
    
    return scores_list


def get_without_p_seq(prompt, model, tokenizer):
    layer_num = model.config.num_hidden_layers

    coefficient_scores_list = [[] for _ in range(layer_num)]
    mask = [None]

    hooks = []
    for layer_i, layer in enumerate(model.model.layers):
        hooks.append(layer.mlp.down_proj.register_forward_hook(
            get_input_mean_hook(layer_i, coefficient_scores_list, mask)
            ))
        
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to("cuda")
    mask[0] = inputs.attention_mask

    with torch.no_grad():
        model(**inputs)

    scores_list = []
    for layer_i in range(layer_num):
        coefficient_scores = coefficient_scores_list[layer_i][0]
        value_vectors = get_down_proj_matrix(model, layer_i).float()
        value_vectors_scaled = coefficient_scores * value_vectors
        value_vectors_length = torch.norm(value_vectors_scaled, dim=0)
        scores_list.append(value_vectors_length.cpu().numpy())

    for hook in hooks:
        hook.remove()

    return scores_list

