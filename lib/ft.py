import matplotlib.pyplot as plt
import csv
import torch
from torch import nn
from datasets import Dataset
from transformers import TrainerCallback, TrainingArguments, Trainer, DataCollatorForLanguageModeling


def get_ft_dataset(train_texts, val_texts, tokenizer):
    train_dataset = Dataset.from_dict({"text": train_texts})
    val_dataset = Dataset.from_dict({"text": val_texts})

    def tokenize(example):
        return tokenizer(
            example["text"],
            truncation=True,
            max_length=2048,
            padding=False
        )

    train_dataset = train_dataset.map(tokenize, batched=True, remove_columns=["text"])
    val_dataset = val_dataset.map(tokenize, batched=True, remove_columns=["text"])

    return train_dataset, val_dataset


class LossRecorderCallback(TrainerCallback):
    def __init__(self):
        self.train_losses = []
        self.eval_losses = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        if "loss" in logs:
            self.train_losses.append((state.global_step, logs["loss"]))
        if "eval_loss" in logs:
            self.eval_losses.append((state.global_step, logs["eval_loss"]))


def plot_loss(loss_callback, output_path):
    if not (loss_callback.train_losses and loss_callback.eval_losses):
        return
    
    train_steps, train_losses = zip(*loss_callback.train_losses)
    eval_steps, eval_losses = zip(*loss_callback.eval_losses)

    plt.figure(figsize=(8, 5))
    plt.plot(train_steps, train_losses, label="Train Loss")
    plt.plot(eval_steps, eval_losses, label="Validation Loss")
    plt.xlabel("Global Step")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{output_path}/loss_curve.png")
    plt.show()


def log_vram(device="cuda"):
    GiB = 1024 ** 3
    stats = {
        "vram_allocated_gb": torch.cuda.memory_allocated(device) / GiB,
        "vram_peak_gb": torch.cuda.max_memory_allocated(device) / GiB,
        "vram_reserved_gb": torch.cuda.memory_reserved(device) / GiB,
        "vram_max_reserved_gb": torch.cuda.max_memory_reserved(device) / GiB
    }
    torch.cuda.reset_peak_memory_stats(device)
    return stats


class EfficiencyMonitorCallback(TrainerCallback):
    def __init__(self, log_file, device="cuda"):
        self.device = device
        self.log_file = log_file
        self.rows = []
        self._init_csv()

    def _init_csv(self):
        with open(self.log_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "vram_peak_gb"])

    def on_optimizer_step(self, args, state, control, **kwargs):
        vram = log_vram(self.device)
        row = [state.global_step, vram["vram_peak_gb"]]
        with open(self.log_file, "a", newline="") as f:
            csv.writer(f).writerow(row)
        self.rows.append(row)


def ft_train(
        train_dataset, val_dataset, model, tokenizer, output_path, plot=True, 
        num_train_epochs=2, train_batch_size=64, val_batch_size=16, 
        learning_rate=5e-6, weight_decay=0.1, warmup_ratio=0.1, 
        logging_steps=5, eval_steps=20, seed=42
        ):
    per_device_train_batch_size = 2
    gradient_accumulation_steps = train_batch_size // per_device_train_batch_size

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    loss_callback = LossRecorderCallback()
    effi_callback = EfficiencyMonitorCallback(f"{output_path}/vram_log.csv")
    torch.cuda.reset_peak_memory_stats("cuda")

    training_args = TrainingArguments(
        output_dir=f"{output_path}/model",

        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=val_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,

        learning_rate=learning_rate,
        weight_decay=weight_decay,
        lr_scheduler_type="cosine",
        warmup_ratio=warmup_ratio,

        logging_steps=logging_steps,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_only_model=True,

        seed=seed,
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collator,
        callbacks=[loss_callback, effi_callback],
    )

    trainer.train()

    if plot:
        plot_loss(loss_callback, output_path)


class SplitMLP(nn.Module):
    def __init__(self, orig_mlp, train_idx, freeze_idx):
        super().__init__()
        data_type = orig_mlp.gate_proj.weight.dtype

        self.act_fn = orig_mlp.act_fn
        self.hidden_size = orig_mlp.hidden_size
        self.intermediate_size = orig_mlp.intermediate_size
        self._orig_class = orig_mlp.__class__

        train_idx = torch.tensor(train_idx)
        freeze_idx = torch.tensor(freeze_idx)
        self.register_buffer("freeze_idx", freeze_idx)
        self.register_buffer("train_idx", train_idx)

        self.gate_proj_train = nn.Linear(self.hidden_size, len(train_idx), bias=False, dtype=data_type)
        self.up_proj_train   = nn.Linear(self.hidden_size, len(train_idx), bias=False, dtype=data_type)
        self.down_proj_train = nn.Linear(len(train_idx), self.hidden_size, bias=False, dtype=data_type)

        self.gate_proj_freeze = nn.Linear(self.hidden_size, len(freeze_idx), bias=False, dtype=data_type)
        self.up_proj_freeze   = nn.Linear(self.hidden_size, len(freeze_idx), bias=False, dtype=data_type)
        self.down_proj_freeze = nn.Linear(len(freeze_idx), self.hidden_size, bias=False, dtype=data_type)

        for p in self.gate_proj_freeze.parameters():
            p.requires_grad = False
        for p in self.up_proj_freeze.parameters():
            p.requires_grad = False
        for p in self.down_proj_freeze.parameters():
            p.requires_grad = False

        self._load_from_original(orig_mlp)

    def _load_from_original(self, orig):
        W_gate = orig.gate_proj.weight.detach()
        W_up = orig.up_proj.weight.detach()
        W_down = orig.down_proj.weight.detach()

        self.gate_proj_train.weight.data.copy_(W_gate[self.train_idx])
        self.gate_proj_freeze.weight.data.copy_(W_gate[self.freeze_idx])

        self.up_proj_train.weight.data.copy_(W_up[self.train_idx])
        self.up_proj_freeze.weight.data.copy_(W_up[self.freeze_idx])

        self.down_proj_train.weight.data.copy_(W_down[:, self.train_idx])
        self.down_proj_freeze.weight.data.copy_(W_down[:, self.freeze_idx])

    def forward(self, x):
        output_train = self.down_proj_train(self.act_fn(self.gate_proj_train(x)) * self.up_proj_train(x))
        output_freeze = self.down_proj_freeze(self.act_fn(self.gate_proj_freeze(x)) * self.up_proj_freeze(x))
        return output_train + output_freeze


def split_mlp(model, train_idx_list, freeze_idx_list):
    for i, layer in enumerate(model.model.layers):
        layer.mlp = SplitMLP(layer.mlp, train_idx_list[i], freeze_idx_list[i]).to("cuda")


def merge_one_mlp(layer, split_mlp, config):
    orig_class = split_mlp._orig_class
    data_type = split_mlp.gate_proj_train.weight.dtype
    new_mlp = orig_class(config).to(data_type).to("cuda")

    train_idx = split_mlp.train_idx
    freeze_idx = split_mlp.freeze_idx

    with torch.no_grad():
        new_mlp.gate_proj.weight.index_copy_(0, train_idx, split_mlp.gate_proj_train.weight)
        new_mlp.gate_proj.weight.index_copy_(0, freeze_idx, split_mlp.gate_proj_freeze.weight)

        new_mlp.up_proj.weight.index_copy_(0, train_idx, split_mlp.up_proj_train.weight)
        new_mlp.up_proj.weight.index_copy_(0, freeze_idx, split_mlp.up_proj_freeze.weight)

        new_mlp.down_proj.weight.index_copy_(1, train_idx, split_mlp.down_proj_train.weight)
        new_mlp.down_proj.weight.index_copy_(1, freeze_idx, split_mlp.down_proj_freeze.weight)

    layer.mlp = new_mlp


def merge_mlp(model):
    for layer in model.model.layers:
        merge_one_mlp(layer, layer.mlp, model.config)
