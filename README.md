# Subspace Alignment Score: Locating Domain-Relevant Important Parameters in Large Language Models

## Introduction

This repository is for the EMNLP 2026 paper: [Subspace Alignment Score: Locating Domain-Relevant Important Parameters in Large Language Models](https://aclanthology.org/2026.emnlp-main.1504/).

- We analyze the geometric structure of the hidden state space in LLMs, revealing the distribution patterns and hierarchical evolution patterns of domain knowledge within hidden state space.
- We propose a novel parameter evaluation method that, compared to baseline methods, more accurately locates domain-relevant important parameters.
- We conduct structured fine-tuning on domain-relevant important parameters, which achieves better generalization ability while significantly reducing training costs.


## Overview

<p align="center">
    <img src="assets/sas_pipline.png" alt="Method" style="width: 60%; height: auto;" />
</p>

- **(a) Domain Subspace Extraction**. We use PCA to extract the domain subspaces $`\mathcal{S}^l`$ spanned by the domain‑specific samples' hidden‑state representations.
- **(b) Subspace Alignment Score (SAS)**. SAS works at the layer level of LLMs, using the projection matrix $`\boldsymbol{P}^l`$ to project weighted value vectors $`\{\bar{m}^l_j\boldsymbol{v}^l_j \mid j=1, 2, \dots, d_{in}\}`$ into the domain subspace $`\mathcal{S}^l`$ to quantify their contributions to the main information flow.


## Running the Experiments

This repository uses **LLaMA3.1-8B** as an example. The three entry scripts correspond to the paper's domain subspace analysis, important parameters localization, and important parameters fine-tuning experiments. For a quick overview of the core implementation, see [Core Implementation](CORE_IMPLEMENTATION.md).

### Setup

- **Dependencies**: The code requires the following Python packages: `torch`, `transformers`, `accelerate`, `datasets`, `numpy`, `pandas`, `scikit-learn`, `kneed`, `tqdm`, `matplotlib`, and `seaborn`.
- **Model**: Place the Hugging Face weights and configuration files for [LLaMA3.1-8B](https://huggingface.co/meta-llama/Llama-3.1-8B) in `../models/Llama-3.1-8B/`, or set `model_path` in the entry scripts and relevant notebooks to your local model directory.
- **Dataset**: We provide the dataset used in our work in `dataset/split/`, ready for direct use. To prepare the dataset yourself, see the [dataset instruction](dataset/README.md).

### Domain Subspace Analysis

Run [run_analysis.py](run_analysis.py) to extract residual stream representations and compute mean principal angle similarity (MPAS) across domains and layers:

```bash
python3 run_analysis.py
```

| Output path | Contents |
| --- | --- |
| `scores/llama/rs_outputs_{subject}_0.pth` and `scores/llama/rs_outputs_{subject}_1.pth` | Per-layer representations for the two halves of each domain dataset. |
| `results/llama/mpas_domain/similarity_layer_{layer_i}.csv` | Cross-domain similarity at each layer, with zero-based layer indices. |
| `results/llama/mpas_layer/similarity_{domain}.csv` | Cross-layer similarity for each domain. |

After the script finishes, run the following two plotting notebooks:

| Notebook | Function | Output path |
| --- | --- | --- |
| [plot_mpas_domain.ipynb](plot_mpas_domain.ipynb) | Plots cross-domain similarity heatmaps for layers 1, 16, and 32. | `results/llama/mpas_domain.pdf` |
| [plot_mpas_layer.ipynb](plot_mpas_layer.ipynb) | Plots cross-layer similarity heatmaps for each domain. | `results/llama/mpas_{domain}.pdf` |

### Important Parameters Localization

Run [run_localization.py](run_localization.py) to compute domain projection matrices, compare SAS with baseline methods, and run projection ablation experiments:

```bash
python3 run_localization.py
```

| Output path | Contents |
| --- | --- |
| `scores/llama/projection_matrix_{subject}.pth` | Per-layer projection matrices for each domain. |
| `results/llama/prob_eval.csv` and `results/llama/mrr_eval.csv` | Correct-answer probability and mean reciprocal rank (MRR) for the method comparisons. |
| `results/llama/prob_abl.csv` and `results/llama/mrr_abl.csv` | Corresponding metrics for the ablation experiments. |

### Important Parameters Fine-Tuning

Run [run_ft.py](run_ft.py) to perform full fine-tuning, domain important parameters fine-tuning (2%-10%), and random parameters fine-tuning (10%) across six domains, and evaluate training and test perplexity (PPL):

```bash
python3 run_ft.py
```

| Output path | Contents |
| --- | --- |
| `scores/llama/scores_list_{subject}.pkl` | Per-layer SAS for each domain. |
| `results/llama/train_results.csv` and `results/llama/test_results.csv` | PPL results for the original model and each fine-tuning strategy. |
| `results/llama/vram_info/` | GPU memory logs for each fine-tuning run. |

We do not retain fine-tuned model weights by default. To retain them, uncomment the corresponding code.

After fine-tuning, run `cal_gap.ipynb` and `cal_vram.ipynb` to summarize the results. `cal_params.ipynb` only requires the model and can run independently.

| Notebook | Function | Output |
| --- | --- | --- |
| [cal_gap.ipynb](cal_gap.ipynb) | Computes Test/Train Gap. | `results/llama/gap_results.csv` |
| [cal_vram.ipynb](cal_vram.ipynb) | Summarizes peak GPU memory usage and its average across domains for each fine-tuning strategy. | `results/llama/vram_peak_info.csv` |
| [cal_params.ipynb](cal_params.ipynb) | Computes the trainable ratio at each channel-selection ratio. | Printed in the notebook; no separate file is saved. |

## Citation

```
@inproceedings{wu-etal-2026-subspace,
    title = "Subspace Alignment Score: Locating Domain-Relevant Important Parameters in Large Language Models",
    author = "Wu, Le  and
      Wu, Jiayi  and
      Xiong, Jixiang  and
      Mo, Mengfa  and
      Xin, Jingmin",
    booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing",
    year = "2026",
    pages = "34347--34366"
}
```
