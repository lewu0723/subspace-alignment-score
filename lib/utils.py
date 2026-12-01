import torch
from torch import nn
from kneed import KneeLocator


def get_input_mean_hook(layer_i, input_list, mask):
    def hook(module, input, output):
        m = mask[0].to(input[0].device)  # shape: (batch_size, seq_len)
        valid_length = m.sum(dim=1)
        input_sum = (input[0].detach() * m.unsqueeze(-1)).sum(dim=1)
        input_mean = input_sum.float() / valid_length.unsqueeze(-1)
        input_list[layer_i].append(input_mean)
    return hook


def get_output_mean_hook(layer_i, output_list, mask):
    def hook(module, input, output):
        m = mask[0].to(output.device)  # shape: (batch_size, seq_len)
        valid_length = m.sum(dim=1)
        output_sum = (output.detach() * m.unsqueeze(-1)).sum(dim=1)
        output_mean = output_sum.float() / valid_length.unsqueeze(-1)
        output_list[layer_i].append(output_mean)
    return hook


def get_input_last_hook(layer_i, input_list, last_token_position):
    def hook(module, input, output):
        last_tp = last_token_position[0]
        input_last = input[0].detach()[range(len(last_tp)), last_tp.tolist()].clone()  # shape: (batch_size, hidden_size)
        input_list[layer_i].append(input_last)
    return hook


def get_output_last_hook(layer_i, output_list, last_token_position):
    def hook(module, input, output):
        last_tp = last_token_position[0]
        output_last = output.detach()[range(len(last_tp)), last_tp.tolist()].clone()  # shape: (batch_size, hidden_size)
        output_list[layer_i].append(output_last)
    return hook


def get_output_grad_hook(layer_i, activations):
    def hook(module, input, output):
        activations[layer_i] = output
        output.retain_grad()
    return hook


def get_down_proj_matrix(model, layer_i):
    return model.model.layers[layer_i].mlp.down_proj.weight.detach()


def get_projection_matrix(X):
    n_samples, hidden_size = X.shape
    cov_matrix = (X.T @ X) / n_samples

    eigvals, eigvecs = torch.linalg.eigh(cov_matrix)
    eigvals, eigvecs = eigvals.flip(dims=[0]), eigvecs.flip(dims=[1])

    total_var = eigvals.sum()
    var_ratio = eigvals.cumsum(0) / total_var
    kneedle = KneeLocator(range(1, hidden_size + 1), var_ratio.cpu().numpy(), curve="concave", direction="increasing")
    num_components = kneedle.knee

    stds = torch.sqrt(eigvals[:num_components])
    principal_components = eigvecs[:, :num_components]

    return principal_components * stds


def get_principal_components(X):
    n_samples, hidden_size = X.shape
    cov_matrix = (X.T @ X) / n_samples

    eigvals, eigvecs = torch.linalg.eigh(cov_matrix)
    eigvals, eigvecs = eigvals.flip(dims=[0]), eigvecs.flip(dims=[1])

    total_var = eigvals.sum()
    var_ratio = eigvals.cumsum(0) / total_var
    kneedle = KneeLocator(range(1, hidden_size + 1), var_ratio.cpu().numpy(), curve="concave", direction="increasing")
    num_components = kneedle.knee
    principal_components = eigvecs[:, :num_components]

    return principal_components


def get_principal_angles(U, V):
    M = U.T @ V
    svd_res = torch.linalg.svdvals(M)
    cosines = svd_res.clamp(min=0.0, max=1.0)
    angles = torch.arccos(cosines)
    return angles, cosines


def get_prob(vector, final_var, norm_weight, unembedding_weight):
    vector = vector * torch.rsqrt(final_var + 1e-6)
    vector_rmsn = vector * norm_weight
    vector_bsvalues = vector_rmsn @ unembedding_weight.T
    prob = nn.Softmax(-1)(vector_bsvalues)
    return prob


def get_prompt(text, category, categories, options):
    option_mapping = dict(zip(options, categories))
    
    correct_option = None
    for letter, cat in option_mapping.items():
        if cat == category:
            correct_option = letter
            break
    
    categories_str = "\n".join(
        f"{letter}. {cat}" for letter, cat in option_mapping.items()
    )
    
    prompt = (
        "Classify the following abstract into exactly one category. "
        "Without any explanation, output only the letter of the correct option. \n\n"
        f"Abstract:\n{text}\n\n"
        "Categories:\n"
        f"{categories_str}\n\n"
        "Answer:"
    )
    
    return prompt, correct_option
