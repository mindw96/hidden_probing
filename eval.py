import torch
import torch.nn as nn
import numpy as np
import json
import argparse
import re
from pathlib import Path
from typing import List, Dict, Tuple
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from sklearn.metrics import roc_auc_score, average_precision_score
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import MaxNLocator
import os
import warnings
import time

warnings.filterwarnings('ignore')

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif', 'serif'],
    'font.size': 11,
    'axes.titlesize': 12,
    'axes.labelsize': 11,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9,
    
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    
    'lines.linewidth': 1.5,
    'lines.markersize': 6,
    'axes.linewidth': 0.8,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linewidth': 0.5,
    
    'legend.framealpha': 0.9,
    'legend.edgecolor': '0.8',
    
    'figure.constrained_layout.use': True,
})

class ValueNetwork(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.proj = nn.Linear(hidden_dim, 512)
        
        self.relu = nn.ReLU()
        self.dp = nn.Dropout(0.3)
        self.head = nn.Linear(512, 1)
    
    def forward(self, x):
        x = self.input_norm(x)
        x = self.proj(x)
        x = self.relu(x)
        x = self.dp(x)
        return self.head(x)

class DifficultyEstimator:
    def __init__(self, model: nn.Module, device: str):
        self.model = model.to(device)
        self.model.eval()
        self.device = device
    
    @torch.no_grad()
    def predict(self, h0: torch.Tensor) -> float:
        h = h0.to(self.device)
        if h.dim() == 1:
            h = h.unsqueeze(0)
        logit = self.model(h).squeeze()
        prob = torch.sigmoid(logit).item()
        
        return prob
    
    @torch.no_grad()
    def predict_batch(self, h0_batch: torch.Tensor) -> Tuple[np.ndarray, List[str]]:
        h = h0_batch.to(self.device)
        logits = self.model(h).squeeze(-1)
        probs = torch.sigmoid(logits).cpu().numpy()
        
        return probs
    
    @classmethod
    def load(cls, checkpoint_dir: str, device: str = "cuda") -> 'DifficultyEstimator':
        config_path = Path(checkpoint_dir) / "config.json"
        if config_path.exists():
            with open(config_path, 'r') as f:
                config = json.load(f)
            hidden_dim = config.get('hidden_dim', 3584)
        else:
            hidden_dim = 3584
        
        ckpt_path = Path(checkpoint_dir) / "checkpoint.pt"
        if not ckpt_path.exists():
             ckpt_path = Path(checkpoint_dir)

        ckpt = torch.load(ckpt_path, map_location=device)
        
        # dict 구조 처리
        if isinstance(ckpt, dict) and 'model' in ckpt:
            state_dict = ckpt['model']
            hidden_dim = ckpt.get('hidden_dim', hidden_dim)
        else:
            state_dict = ckpt

        model = ValueNetwork(hidden_dim)
        model.load_state_dict(state_dict, strict=False)
        
        return cls(model, device)


class HiddenStateExtractor:
    def __init__(self, model_name: str, device: str = "cuda"):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            dtype=torch.float16,
            device_map="auto",
        )
        self.model.eval()
        self.device = device
        self.hidden_dim = self.model.config.hidden_size
    
    def format_math_prompt(self, question: str) -> str:
        return f"""Solve the following math problem step by step. At the end, provide the final numerical answer after "####".

                    Question: {question}

                    Solution: Let me solve this step by step.
                """
    
    def format_mcq_prompt(self, question: str, choices: List[str]) -> str:
        choices_text = "\n".join(choices)
        num_choices = len(choices)
        if num_choices == 5:
            choice_hint = "A, B, C, D, or E"
        else:
            choice_hint = "A, B, C, or D"
        
        return f"""Answer the following multiple choice question. Think step by step and provide your answer as a single letter ({choice_hint}).

                    Question: {question}

                    Options:
                    {choices_text}

                    Answer:"""

    def format_prompt(self, item: Dict) -> str:
        task_type = item.get("task_type", "math")
        if task_type == "mcq":
            return self.format_mcq_prompt(item["question"], item.get("choices", []))
        else:
            return self.format_math_prompt(item["question"])

    @torch.no_grad()
    def extract_h0(self, question: str, item: Dict = None) -> torch.Tensor:
        if item is not None:
            prompt = self.format_prompt(item)
        else:
            prompt = self.format_math_prompt(question)
        
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
            padding=True
        ).to(self.model.device)
        
        outputs = self.model(
            **inputs,
            output_hidden_states=True,
            return_dict=True
        )
        
        hidden = outputs.hidden_states[-1]
        
        attention_mask = inputs['attention_mask'].unsqueeze(-1).float()
        masked_hidden = hidden * attention_mask
        sum_hidden = torch.sum(masked_hidden, dim=1)
        sum_mask = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
        mean_pooled = sum_hidden / sum_mask
        
        h0 = mean_pooled.squeeze(0).cpu().float()
        return h0
    
    @torch.no_grad()
    def extract_h0_batch(self, questions: List[str], batch_size: int = 16) -> torch.Tensor:
        all_h0 = []
        
        for i in tqdm(range(0, len(questions), batch_size), desc="Extracting h0"):
            batch_q = questions[i:i+batch_size]
            prompts = [self.format_math_prompt(q) for q in batch_q]
            
            inputs = self.tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024
            ).to(self.model.device)
            
            outputs = self.model(
                **inputs,
                output_hidden_states=True,
                return_dict=True
            )
            
            hidden = outputs.hidden_states[-1]
            
            attention_mask = inputs['attention_mask'].unsqueeze(-1).float()
            masked_hidden = hidden * attention_mask
            sum_hidden = torch.sum(masked_hidden, dim=1)
            sum_mask = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
            mean_pooled = sum_hidden / sum_mask
            
            all_h0.append(mean_pooled.cpu())
        
        return torch.cat(all_h0, dim=0)
    
    @torch.no_grad()
    def generate_response(self, question: str, max_tokens: int = 512, temperature: float = 0.7) -> str:
        """응답 생성"""
        prompt = self.format_math_prompt(question)
        
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024
        ).to(self.model.device)
        
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            do_sample=True,
            top_p=0.95,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        
        response = self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:], 
            skip_special_tokens=True
        )
        return response
    

class Evaluator:
    def __init__(
        self,
        extractor: HiddenStateExtractor,
        estimator: DifficultyEstimator,
    ):
        self.extractor = extractor
        self.estimator = estimator
    
    def evaluate(
        self,
        questions: List[Dict],
    ):
        all_h0 = []
        all_probs = []
        
        for item in tqdm(questions, desc="Evaluating"):
            question = item['question']
            
            h0 = self.extractor.extract_h0(question)
            all_h0.append(h0)
            
            prob = self.estimator.predict(h0)
            all_probs.append(prob)
        
        return all_probs


def plot_metrics_by_layer(all_layer_results: List[Dict], save_dir: str):
    os.makedirs(save_dir, exist_ok=True)
    
    layers = [r['layer'] for r in all_layer_results]
    accuracies = [r['accuracy'] for r in all_layer_results]
    accuracies_easy = [r['accuracy_easy'] for r in all_layer_results]
    accuracies_hard = [r['accuracy_hard'] for r in all_layer_results]
    auc_rocs = [r['auc_roc'] if r['auc_roc'] is not None else 0 for r in all_layer_results]
    auc_prs = [r['auc_pr'] if r['auc_pr'] is not None else 0 for r in all_layer_results]
    f1s = [r['f1'] for r in all_layer_results]
    macro_f1s = [r['macro_f1'] for r in all_layer_results]
    precisions = [r['precision'] for r in all_layer_results]
    recalls = [r['recall'] for r in all_layer_results]
    
    colors = {
        'accuracy': '#0077BB',
        'accuracy_easy': '#33BBEE',
        'accuracy_hard': '#AA3377',
        'auc_roc': '#EE7733',
        'auc_pr': '#009988',
        'f1': '#CC3311',
        'macro_f1': '#EE3377',
        'precision': '#33BBEE',
        'recall': '#AA3377',
    }
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    ax.plot(layers, accuracies, 'o-', color=colors['accuracy'], label='Accuracy', markersize=5)
    ax.plot(layers, auc_rocs, 's-', color=colors['auc_roc'], label='AUC-ROC', markersize=5)
    ax.plot(layers, macro_f1s, '^-', color=colors['macro_f1'], label='Macro F1', markersize=5)

    best_acc_idx = np.argmax(accuracies)
    best_auc_idx = np.argmax(auc_rocs)
    best_f1_idx = np.argmax(macro_f1s)
    
    ax.scatter([layers[best_acc_idx]], [accuracies[best_acc_idx]], 
               s=150, facecolors='none', edgecolors=colors['accuracy'], linewidths=2, zorder=5)
    ax.scatter([layers[best_auc_idx]], [auc_rocs[best_auc_idx]], 
               s=150, facecolors='none', edgecolors=colors['auc_roc'], linewidths=2, zorder=5)
    ax.scatter([layers[best_f1_idx]], [macro_f1s[best_f1_idx]], 
               s=150, facecolors='none', edgecolors=colors['macro_f1'], linewidths=2, zorder=5)
    
    ax.set_xlabel('Layer Index')
    ax.set_ylabel('Score')
    ax.set_title('Classification Performance by Hidden Layer')
    ax.legend(loc='lower right')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlim(-0.5, max(layers) + 0.5)
    ax.set_ylim(0.4, 1.0)
    
    plt.savefig(os.path.join(save_dir, 'metrics_by_layer.pdf'), format='pdf')
    plt.savefig(os.path.join(save_dir, 'metrics_by_layer.png'), format='png')
    plt.close()
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    ax.plot(layers, accuracies, 'o-', color=colors['accuracy'], label='Overall Accuracy', markersize=5, linewidth=2)
    ax.plot(layers, accuracies_easy, 's--', color=colors['accuracy_easy'], label='Easy Accuracy', markersize=5, linewidth=1.5)
    ax.plot(layers, accuracies_hard, '^--', color=colors['accuracy_hard'], label='Hard Accuracy', markersize=5, linewidth=1.5)

    best_overall_idx = np.argmax(accuracies)
    best_easy_idx = np.argmax(accuracies_easy)
    best_hard_idx = np.argmax(accuracies_hard)
    
    ax.scatter([layers[best_overall_idx]], [accuracies[best_overall_idx]], 
               s=150, facecolors='none', edgecolors=colors['accuracy'], linewidths=2, zorder=5)
    ax.scatter([layers[best_easy_idx]], [accuracies_easy[best_easy_idx]], 
               s=150, facecolors='none', edgecolors=colors['accuracy_easy'], linewidths=2, zorder=5)
    ax.scatter([layers[best_hard_idx]], [accuracies_hard[best_hard_idx]], 
               s=150, facecolors='none', edgecolors=colors['accuracy_hard'], linewidths=2, zorder=5)
    
    ax.fill_between(layers, accuracies_easy, accuracies_hard, alpha=0.1, color='gray')
    
    ax.set_xlabel('Layer Index')
    ax.set_ylabel('Accuracy')
    ax.set_title('Per-Class Accuracy by Hidden Layer')
    ax.legend(loc='lower right')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlim(-0.5, max(layers) + 0.5)
    ax.set_ylim(0.3, 1.0)
    
    plt.savefig(os.path.join(save_dir, 'easy_hard_accuracy.pdf'), format='pdf')
    plt.savefig(os.path.join(save_dir, 'easy_hard_accuracy.png'), format='png')
    plt.close()

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    
    ax = axes[0, 0]
    ax.plot(layers, accuracies, 'o-', color=colors['accuracy'], label='Overall', linewidth=1.5)
    ax.plot(layers, accuracies_easy, 's--', color=colors['accuracy_easy'], label='Easy', linewidth=1.2)
    ax.plot(layers, accuracies_hard, '^--', color=colors['accuracy_hard'], label='Hard', linewidth=1.2)
    ax.set_xlabel('Layer Index')
    ax.set_ylabel('Accuracy')
    ax.set_title('(a) Per-Class Accuracy')
    ax.legend(loc='lower right')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    
    ax = axes[0, 1]
    ax.plot(layers, f1s, 'o-', color=colors['f1'], label='F1 (Easy)')
    ax.plot(layers, macro_f1s, 's-', color=colors['macro_f1'], label='Macro F1')
    ax.set_xlabel('Layer Index')
    ax.set_ylabel('Score')
    ax.set_title('(b) F1 Scores')
    ax.legend(loc='lower right')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    
    ax = axes[1, 0]
    ax.plot(layers, precisions, 'o-', color=colors['precision'], label='Precision')
    ax.plot(layers, recalls, 's-', color=colors['recall'], label='Recall')
    ax.set_xlabel('Layer Index')
    ax.set_ylabel('Score')
    ax.set_title('(c) Precision & Recall')
    ax.legend(loc='lower right')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    
    ax = axes[1, 1]
    ax.plot(layers, auc_rocs, 'o-', color=colors['auc_roc'], label='AUC-ROC')
    ax.plot(layers, auc_prs, 's-', color=colors['auc_pr'], label='AUC-PR')
    ax.set_xlabel('Layer Index')
    ax.set_ylabel('Score')
    ax.set_title('(d) AUC-ROC & AUC-PR')
    ax.legend(loc='lower right')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    
    plt.savefig(os.path.join(save_dir, 'all_metrics_grid.pdf'), format='pdf')
    plt.savefig(os.path.join(save_dir, 'all_metrics_grid.png'), format='png')
    plt.close()
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    metrics_names = ['Accuracy', 'AUC-ROC', 'AUC-PR', 'F1', 'Macro F1']
    metrics_data = [accuracies, auc_rocs, auc_prs, f1s, macro_f1s]
    
    best_values = [max(m) for m in metrics_data]
    worst_values = [min(m) for m in metrics_data]
    best_layers_list = [layers[np.argmax(m)] for m in metrics_data]
    worst_layers_list = [layers[np.argmin(m)] for m in metrics_data]
    
    x = np.arange(len(metrics_names))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, best_values, width, label='Best Layer', color='#0077BB', edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x + width/2, worst_values, width, label='Worst Layer', color='#BBBBBB', edgecolor='black', linewidth=0.5)
    
    for bar, layer in zip(bars1, best_layers_list):
        height = bar.get_height()
        ax.annotate(f'L{layer}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=8, fontweight='bold')
    
    for bar, layer in zip(bars2, worst_layers_list):
        height = bar.get_height()
        ax.annotate(f'L{layer}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=8)
    
    ax.set_ylabel('Score')
    ax.set_title('Best vs Worst Layer Performance')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names)
    ax.legend(loc='lower right')
    ax.set_ylim(0, 1.15)
    
    plt.savefig(os.path.join(save_dir, 'best_worst_comparison.pdf'), format='pdf')
    plt.savefig(os.path.join(save_dir, 'best_worst_comparison.png'), format='png')
    plt.close()
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    metrics_matrix = np.array([
        accuracies, accuracies_easy, accuracies_hard, 
        auc_rocs, auc_prs, f1s, macro_f1s, precisions, recalls
    ])
    
    metrics_labels = ['Overall Acc', 'Easy Acc', 'Hard Acc', 
                      'AUC-ROC', 'AUC-PR', 'F1', 'Macro F1', 'Precision', 'Recall']
    
    im = ax.imshow(metrics_matrix, aspect='auto', cmap='RdYlBu', vmin=0.4, vmax=1.0)
    
    ax.set_xticks(np.arange(len(layers)))
    ax.set_xticklabels(layers)
    ax.set_yticks(np.arange(len(metrics_labels)))
    ax.set_yticklabels(metrics_labels)
    ax.set_xlabel('Layer Index')
    ax.set_title('Performance Heatmap Across Layers')
    
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Score')

    for i, metric_values in enumerate(metrics_matrix):
        best_idx = np.argmax(metric_values)
        ax.scatter(best_idx, i, marker='*', s=200, c='black', zorder=5)
    
    plt.savefig(os.path.join(save_dir, 'metrics_heatmap.pdf'), format='pdf')
    plt.savefig(os.path.join(save_dir, 'metrics_heatmap.png'), format='png')
    plt.close()
    
    fig, ax = plt.subplots(figsize=(7, 5))
    
    n_layers = len(layers)
    third = n_layers // 3
    
    early_layers = slice(0, third)
    middle_layers = slice(third, 2*third)
    late_layers = slice(2*third, n_layers)
    
    regions = ['Early\n(L0-L{})'.format(third-1), 
               'Middle\n(L{}-L{})'.format(third, 2*third-1), 
               'Late\n(L{}-L{})'.format(2*third, n_layers-1)]
    
    metrics_for_regions = {
        'Overall Acc': accuracies,
        'Easy Acc': accuracies_easy,
        'Hard Acc': accuracies_hard,
        'AUC-ROC': auc_rocs,
    }
    
    x = np.arange(len(regions))
    width = 0.2
    multiplier = 0
    
    region_colors = ['#0077BB', '#33BBEE', '#AA3377', '#EE7733']
    
    for (metric_name, metric_values), color in zip(metrics_for_regions.items(), region_colors):
        early_avg = np.mean(metric_values[early_layers])
        middle_avg = np.mean(metric_values[middle_layers])
        late_avg = np.mean(metric_values[late_layers])
        
        offset = width * multiplier
        bars = ax.bar(x + offset, [early_avg, middle_avg, late_avg], width, 
                      label=metric_name, color=color, edgecolor='black', linewidth=0.5)
        early_std = np.std(metric_values[early_layers])
        middle_std = np.std(metric_values[middle_layers])
        late_std = np.std(metric_values[late_layers])
        ax.errorbar(x + offset, [early_avg, middle_avg, late_avg], 
                    yerr=[early_std, middle_std, late_std], 
                    fmt='none', color='black', capsize=3, linewidth=1)
        
        multiplier += 1
    
    ax.set_ylabel('Average Score')
    ax.set_title('Performance by Layer Depth')
    ax.set_xticks(x + width)
    ax.set_xticklabels(regions)
    ax.legend(loc='lower right')
    ax.set_ylim(0.4, 1.0)
    
    plt.savefig(os.path.join(save_dir, 'layer_depth_analysis.pdf'), format='pdf')
    plt.savefig(os.path.join(save_dir, 'layer_depth_analysis.png'), format='png')
    plt.close()
    
    fig, ax = plt.subplots(figsize=(7, 4.5))
    
    ax.plot(layers, accuracies, 'o-', color=colors['accuracy'], 
            label='Overall', markersize=5, linewidth=2)
    ax.plot(layers, accuracies_easy, 's--', color=colors['accuracy_easy'], 
            label='Easy', markersize=4, linewidth=1.5, alpha=0.8)
    ax.plot(layers, accuracies_hard, '^--', color=colors['accuracy_hard'], 
            label='Hard', markersize=4, linewidth=1.5, alpha=0.8)

    ax.fill_between(layers, accuracies_easy, accuracies_hard, alpha=0.1, color='gray')
    
    best_overall_idx = np.argmax(accuracies)
    ax.axvline(x=layers[best_overall_idx], color='gray', linestyle='--', 
               linewidth=1, alpha=0.7)
    ax.annotate(f'Best: L{layers[best_overall_idx]}', 
                xy=(layers[best_overall_idx], max(accuracies)),
                xytext=(5, 5), textcoords='offset points',
                fontsize=9, fontweight='bold')
    
    ax.set_xlabel('Layer Index')
    ax.set_ylabel('Accuracy')
    ax.legend(loc='lower right', framealpha=0.95)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlim(-0.5, max(layers) + 0.5)
    ax.set_ylim(0.3, 1.0)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.savefig(os.path.join(save_dir, 'main_figure.pdf'), format='pdf')
    plt.savefig(os.path.join(save_dir, 'main_figure.png'), format='png')
    plt.close()
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    acc_gap = np.array(accuracies_easy) - np.array(accuracies_hard)

    bar_colors = ['#33BBEE' if g >= 0 else '#AA3377' for g in acc_gap]
    
    bars = ax.bar(layers, acc_gap, color=bar_colors, edgecolor='black', linewidth=0.5)
    
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax.axhline(y=np.mean(acc_gap), color='red', linestyle='--', linewidth=1, 
               label=f'Mean Gap: {np.mean(acc_gap):.3f}')
    
    ax.set_xlabel('Layer Index')
    ax.set_ylabel('Accuracy Gap (Easy - Hard)')
    ax.set_title('Per-Class Accuracy Gap by Layer')
    ax.legend(loc='upper right')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlim(-0.5, max(layers) + 0.5)
    
    plt.savefig(os.path.join(save_dir, 'accuracy_gap.pdf'), format='pdf')
    plt.savefig(os.path.join(save_dir, 'accuracy_gap.png'), format='png')
    plt.close()
    
    print(f"\nPlots saved to: {save_dir}")
    print("  - metrics_by_layer.pdf/png")
    print("  - easy_hard_accuracy.pdf/png (NEW)")
    print("  - all_metrics_grid.pdf/png")
    print("  - best_worst_comparison.pdf/png")
    print("  - metrics_heatmap.pdf/png")
    print("  - layer_depth_analysis.pdf/png")
    print("  - main_figure.pdf/png (recommended for paper)")
    print("  - accuracy_gap.pdf/png (NEW)")


def main():
    parser = argparse.ArgumentParser(description="Test Difficulty Estimator on GSM8K")
    parser.add_argument("--size", type=str, default='7B')
    parser.add_argument("--is_math", action="store_true")
    parser.add_argument("--dataset", type=str, default="gsm8k", 
                        choices=['gsm8k', 'math', 'csqa', 'commonsense_qa', 'hellaswag', 'arc', 'arc_challenge', 'arc_easy'])
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_file", type=str, default="evaluation_results.jsonl", help="Path to save JSONL results")
    
    args = parser.parse_args()

    dataset_name = args.dataset
 
    if dataset_name == 'arc_challenge':
        dataset_name = 'arc'
    
    num_layers = {
        '0.5B': 25,
        '1.5B': 29,
        '3B': 37,
        '7B': 29,
    }
    
    size = args.size
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if args.is_math:
        dataset_path = f"/mnt/raid5/mindw/icml/data/{dataset_name}/test_{dataset_name}_Math_{size}_temp07.json"
        overall_summary_path = f"/mnt/raid5/mindw/icml/{dataset_name}/Math_{size}/pool_results/overall_summary.json"
        plot_dir = f"/mnt/raid5/mindw/icml/{dataset_name}/Math_{size}/pool_results/figures"
        print(f"Loading dataset: {dataset_path}")
        dataset = load_dataset("json", data_files=dataset_path)['train']['data']
    
        model_name = f"Qwen/Qwen2.5-Math-{size}-Instruct"
        extractor = HiddenStateExtractor(model_name)
    else:
        dataset_path = f"/mnt/raid5/mindw/icml/data/{dataset_name}/test_{dataset_name}_{size}_temp07.json"
        overall_summary_path = f"/mnt/raid5/mindw/icml/{dataset_name}/{size}/simple_results/overall_summary.json"
        plot_dir = f"/mnt/raid5/mindw/icml/{dataset_name}/{size}/simple_results/figures"
        print(f"Loading dataset: {dataset_path}")
        dataset = load_dataset("json", data_files=dataset_path)['train']['data']
    
        model_name = f"Qwen/Qwen2.5-{size}-Instruct"
        extractor = HiddenStateExtractor(model_name)
    
    h0s = []
    for i, item in enumerate(dataset):
        h0 = extractor.extract_h0(item['question'], item)
        h0s.append(h0)

    all_layer_results = []
    
    for idx in range(num_layers[size]):
        if args.is_math:
            model_path = f"/mnt/raid5/mindw/icml/{dataset_name}/Math_{size}/pool_models/{idx}"
            output_path = f"/mnt/raid5/mindw/icml/{dataset_name}/Math_{size}/simple_results/{idx}.json"
        else:
            model_path = f"/mnt/raid5/mindw/icml/{dataset_name}/{size}/simple_models/{idx}"
            output_path = f"/mnt/raid5/mindw/icml/{dataset_name}/{size}/simple_results/{idx}.json"

        preds_output_path = f"/mnt/raid5/mindw/icml/{dataset_name}/{size}/simple_results/{idx}_preds.jsonl" 
        estimator = DifficultyEstimator.load(model_path)
    
        correct_count = 0
        total_count = 0

        all_labels = []
        all_preds = []
        all_probs = []

        tp = 0
        fp = 0
        tn = 0
        fn = 0 
        
        print(f"Results will be saved to: {output_path}")
        with open(output_path, 'w', encoding='utf-8') as f:
            pass
        
        dataset_len = len(dataset)
        batch_lines = []
        
        for i, item in enumerate(dataset):
            question = item['question']
            diff_label = item['is_easy']

            diff_prob = estimator.predict(h0s[i])
            
            if diff_prob > 0.5:
                diff_pred = True
            else:
                diff_pred = False
            
            all_labels.append(diff_label)
            all_preds.append(diff_pred)
            all_probs.append(diff_prob)
            
            if diff_label and diff_pred:
                tp += 1
            elif not diff_label and diff_pred:
                fp += 1
            elif not diff_label and not diff_pred:
                tn += 1
            else:
                fn += 1
            
            is_correct_val = (diff_label == diff_pred)
            if is_correct_val:
                correct_count += 1
            
            total_count += 1
            
            result_record = {
                "index": i,
                "is_correct": bool(is_correct_val),
                "label": bool(diff_label),
                "pred": bool(diff_pred),
                "prob": float(diff_prob)
            }
            batch_lines.append(json.dumps(result_record, ensure_ascii=False))
            
            with open(output_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(result_record, ensure_ascii=False) + "\n")
            
            current_acc = correct_count / total_count
            
            corr = 'O' if is_correct_val else 'X'
        
        if batch_lines:
            with open(preds_output_path, 'a', encoding='utf-8') as f:
                f.write("\n".join(batch_lines) + "\n")
                
        accuracy = correct_count / total_count
        
        labels_binary = [1 if l else 0 for l in all_labels]
        
        try:
            auc_roc = roc_auc_score(labels_binary, all_probs)
        except ValueError:
            auc_roc = None
        
        try:
            auc_pr = average_precision_score(labels_binary, all_probs)
        except ValueError:
            auc_pr = None

        accuracy_easy = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        precision_easy = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall_easy = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_easy = 2 * precision_easy * recall_easy / (precision_easy + recall_easy) if (precision_easy + recall_easy) > 0 else 0.0

        accuracy_hard = tn / (fp + tn) if (fp + tn) > 0 else 0.0
        precision_hard = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        recall_hard = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1_hard = 2 * precision_hard * recall_hard / (precision_hard + recall_hard) if (precision_hard + recall_hard) > 0 else 0.0
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (precision * recall) / (precision + recall) * 2 if (precision + recall) > 0 else 0.0

        macro_accuracy = (accuracy_easy + accuracy_hard) / 2
        macro_precision = (precision_easy + precision_hard) / 2
        macro_recall = (recall_easy + recall_hard) / 2
        macro_f1 = (f1_easy + f1_hard) / 2

        n_easy = tp + fn
        n_hard = tn + fp 
        weighted_accuracy = (accuracy_easy * n_easy + accuracy_hard * n_hard) / total_count if total_count > 0 else 0.0
        weighted_precision = (precision_easy * n_easy + precision_hard * n_hard) / total_count if total_count > 0 else 0.0
        weighted_recall = (recall_easy * n_easy + recall_hard * n_hard) / total_count if total_count > 0 else 0.0
        weighted_f1 = (f1_easy * n_easy + f1_hard * n_hard) / total_count if total_count > 0 else 0.0
        
        harmonic_mean = 2 * (accuracy_easy * accuracy_hard)/(accuracy_easy + accuracy_hard) if (accuracy_easy + accuracy_hard) > 0 else 0.0
        mcc = ((tp * tn) - (fp * fn)) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) if np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) > 0 else 0.0
        balanced_accuracy = (recall_easy + recall_hard)/2
        g_mean = np.sqrt(recall_easy * recall_hard)

        layer_result = {
            "layer": idx,
            "accuracy": accuracy,
            "accuracy_easy": recall_easy,
            "accuracy_hard": recall_hard,
            "auc_roc": auc_roc,
            "auc_pr": auc_pr,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "harmonic_mean": harmonic_mean,
            "mcc": mcc,
            "balanced_accuracy": balanced_accuracy,
            "g_mean": g_mean,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn}
        }
        all_layer_results.append(layer_result)
        
        print("\n" + "="*60)
        print(f"{idx} LAYER EVALUATION RESULTS")
        
        print(f"\n[Per-Class Metrics]")
        print(f"{'Class':<10} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}")
        print("-"*68)
        print(f"{'All':<10} {accuracy:<12.4f} {precision:<12.4f} {recall:<12.4f} {f1:<12.4f} {n_easy+n_hard:<10}")
        print("-"*68)
        print(f"{'Easy':<10} {accuracy_easy:<12.4f} {precision_easy:<12.4f} {recall_easy:<12.4f} {f1_easy:<12.4f} {n_easy:<10}")
        print(f"{'Hard':<10} {accuracy_hard:<12.4f} {precision_hard:<12.4f} {recall_hard:<12.4f} {f1_hard:<12.4f} {n_hard:<10}")
        print("-"*68)
        print(f"{'Macro Avg':<10} {macro_accuracy:<12.4f} {macro_precision:<12.4f} {macro_recall:<12.4f} {macro_f1:<12.4f} {total_count:<10}")
        print(f"{'Weighted':<10} {weighted_accuracy:<12.4f} {weighted_precision:<12.4f} {weighted_recall:<12.4f} {weighted_f1:<12.4f} {total_count:<10}")
        
        if auc_roc is not None:
            print(f"\nAUC-ROC: {auc_roc:.4f}")
        if auc_pr is not None:
            print(f"AUC-PR:  {auc_pr:.4f}")
        
        summary = {
            "accuracy": accuracy,
            "auc_roc": auc_roc,
            "auc_pr": auc_pr,
            "harmonic_mean": harmonic_mean,
            "mcc": mcc,
            "balanced_accuracy": balanced_accuracy,
            "g_mean": g_mean,
            "confusion_matrix": {
                "tp": tp, "fp": fp, "tn": tn, "fn": fn
            },
            "easy_class": {
                "precision": precision_easy,
                "recall": recall_easy,
                "f1": f1_easy,
                "support": n_easy
            },
            "hard_class": {
                "precision": precision_hard,
                "recall": recall_hard,
                "f1": f1_hard,
                "support": n_hard
            },
            "macro_avg": {
                "precision": macro_precision,
                "recall": macro_recall,
                "f1": macro_f1
            },
            "weighted_avg": {
                "precision": weighted_precision,
                "recall": weighted_recall,
                "f1": weighted_f1
            },
            "total_samples": total_count
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"\nSummary saved to: {output_path}")

    print("\n" + "="*80)
    print("BEST LAYER SUMMARY")
    print("="*80)
    
    metrics_to_check = ['accuracy', 'accuracy_easy', 'accuracy_hard', 'auc_roc', 'auc_pr', 'f1', 'macro_f1', 'weighted_f1', 'precision', 'recall', 'harmonic_mean', 'mcc', 'balanced_accuracy', 'g_mean']
    
    best_layers = {}
    for metric in metrics_to_check:
        valid_results = [(r['layer'], r[metric]) for r in all_layer_results if r[metric] is not None]
        if valid_results:
            best_layer, best_value = max(valid_results, key=lambda x: x[1])
            best_layers[metric] = {'layer': best_layer, 'value': best_value}
    
    print(f"\n{'Metric':<15} {'Best Layer':<12} {'Value':<12}")
    print("-"*40)
    for metric, info in best_layers.items():
        print(f"{metric:<15} {info['layer']:<12} {info['value']:<12.4f}")
    
    print("\n" + "-"*80)
    print("ALL LAYERS RANKED BY LAYER")
    print("-"*80)
    sorted_by_acc = sorted(all_layer_results, key=lambda x: x['layer'], reverse=False)
    print(f"{'Layer':<8} {'Easy Acc':<12} {'Hard Acc':<12} {'AUC-ROC':<12} {'AUC-PR':<12} {'Macro-F1':<12} {'Harmonic Mean':<12} {'G-Mean':<12} {'MCC':<12} {'Balanced Accuracy':<12}")
    print("-"*74)
    for rank, r in enumerate(sorted_by_acc, 1):
        auc_roc_str = f"{r['auc_roc']:.4f}" if r['auc_roc'] is not None else "N/A"
        auc_pr_str = f"{r['auc_pr']:.4f}" if r['auc_pr'] is not None else "N/A"
        print(f"{r['layer']:<8} {r['accuracy_easy']:<12.4f} {r['accuracy_hard']:<12.4f} {auc_roc_str:<12} {auc_pr_str:<12} {r['macro_f1']:<12.4f} {r['harmonic_mean']:<12.4f} {r['g_mean']:<12.4f} {r['mcc']:<12.4f} {r['balanced_accuracy']:<12.4f} ")
    
    print("\n" + "-"*80)
    print("ALL LAYERS RANKED BY ACCURACY")
    print("-"*80)
    sorted_by_acc = sorted(all_layer_results, key=lambda x: x['accuracy'], reverse=True)
    print(f"{'Rank':<6} {'Layer':<8} {'Accuracy':<12} {'Easy Acc':<12} {'Hard Acc':<12} {'AUC-ROC':<12} {'AUC-PR':<12} {'F1':<12} {'Macro-F1':<12}")
    print("-"*74)
    for rank, r in enumerate(sorted_by_acc, 1):
        auc_roc_str = f"{r['auc_roc']:.4f}" if r['auc_roc'] is not None else "N/A"
        auc_pr_str = f"{r['auc_pr']:.4f}" if r['auc_pr'] is not None else "N/A"
        print(f"{rank:<6} {r['layer']:<8} {r['accuracy']:<12.4f} {r['accuracy_easy']:<12.4f} {r['accuracy_hard']:<12.4f} {auc_roc_str:<12} {auc_pr_str:<12} {r['f1']:<12.4f} {r['macro_f1']:<12.4f}")
    
    print("\n" + "-"*80)
    print("ALL LAYERS RANKED BY MACRO-F1")
    print("-"*80)
    sorted_by_f1 = sorted(all_layer_results, key=lambda x: x['macro_f1'], reverse=True)
    print(f"{'Rank':<6} {'Layer':<8} {'Macro-F1':<12} {'Accuracy':<12} {'Easy Acc':<12} {'Hard Acc':<12} {'AUC-ROC':<12} {'Precision':<12} {'Recall':<12}")
    print("-"*74)
    for rank, r in enumerate(sorted_by_f1, 1):
        auc_roc_str = f"{r['auc_roc']:.4f}" if r['auc_roc'] is not None else "N/A"
        print(f"{rank:<6} {r['layer']:<8} {r['macro_f1']:<12.4f} {r['accuracy']:<12.4f} {r['accuracy_easy']:<12.4f} {r['accuracy_hard']:<12.4f} {auc_roc_str:<12} {r['precision']:<12.4f} {r['recall']:<12.4f}")
    
    if 'auc_roc' in best_layers:
        print("\n" + "-"*80)
        print("ALL LAYERS RANKED BY AUC-ROC")
        print("-"*80)
        sorted_by_auc = sorted([r for r in all_layer_results if r['auc_roc'] is not None], 
                               key=lambda x: x['auc_roc'], reverse=True)
        print(f"{'Rank':<6} {'Layer':<8} {'AUC-ROC':<12} {'AUC-PR':<12} {'Accuracy':<12} {'Easy Acc':<12} {'Hard Acc':<12} {'Macro-F1':<12}")
        print("-"*62)
        for rank, r in enumerate(sorted_by_auc, 1):
            auc_pr_str = f"{r['auc_pr']:.4f}" if r['auc_pr'] is not None else "N/A"
            print(f"{rank:<6} {r['layer']:<8} {r['auc_roc']:<12.4f} {auc_pr_str:<12} {r['accuracy']:<12.4f} {r['accuracy_easy']:<12.4f} {r['accuracy_hard']:<12.4f} {r['macro_f1']:<12.4f}")

    overall_summary = {
        "best_layers": best_layers,
        "all_layer_results": all_layer_results,
        "ranking_by_accuracy": [{"rank": i+1, "layer": r['layer'], "accuracy": r['accuracy']} 
                                 for i, r in enumerate(sorted_by_acc)],
        "ranking_by_macro_f1": [{"rank": i+1, "layer": r['layer'], "macro_f1": r['macro_f1']} 
                                 for i, r in enumerate(sorted_by_f1)],
    }
    
    
    with open(overall_summary_path, 'w', encoding='utf-8') as f:
        json.dump(overall_summary, f, indent=2, ensure_ascii=False)
        
    print(f"\n{'='*80}")
    print(f"Overall summary saved to: {overall_summary_path}")
    print(f"{'='*80}")

    plot_metrics_by_layer(all_layer_results, plot_dir)

if __name__ == "__main__":
    main()