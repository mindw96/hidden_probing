import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import matthews_corrcoef
import numpy as np
import json
import argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from tqdm import tqdm
import logging
import os


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class EvaluationResults:
    roc_auc: float
    macro_f1: float
    easy_accuracy: float
    hard_accuracy: float
    threshold: float
    total_samples: int
    easy_samples: int
    hard_samples: int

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


class DirectClassificationTrainer:
    def __init__(
        self,
        hidden_dim: int,
        lr: float = 1e-4,
        weight_decay: float = 0.01,
        device: str = "cuda"
    ):
        self.device = device
        self.hidden_dim = hidden_dim
        
        self.model = ValueNetwork(hidden_dim).to(device, dtype=torch.bfloat16)
        
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), 
            lr=lr, 
            weight_decay=weight_decay
        )
        
        self.history = {'train_loss': [], 'val_auc': [], 'val_f1': []}
    
    def prepare_data(self, trajectories: List[Dict]) -> Tuple[torch.Tensor, torch.Tensor]:
        question_data = {}
        
        for traj in trajectories:
            q = traj['question']
            if q not in question_data:
                question_data[q] = {
                    'h0': traj['hidden_states'][0],
                    'rewards': []
                }
            question_data[q]['rewards'].append(traj['reward'])
        
        h0_list = []
        labels = []
        
        for q, data in question_data.items():
            h0_list.append(data['h0'])
            is_easy = all(r > 0.5 for r in data['rewards'])
            labels.append(1.0 if is_easy else 0.0)
        
        X = torch.stack(h0_list)
        y = torch.tensor(labels, dtype=torch.float32)
        
        return X, y
    
    def prepare_eval_data(self, eval_data: List[Dict]) -> Tuple[torch.Tensor, torch.Tensor]:
        """eval_data 형식에서 데이터 추출"""
        h0_list = [item['h0'] for item in eval_data]
        labels = [1.0 if item['is_easy'] else 0.0 for item in eval_data]
        
        X = torch.stack(h0_list)
        y = torch.tensor(labels, dtype=torch.float32)
        
        return X, y
    
    def train(
        self,
        train_data: Dict,
        val_data: Optional[Dict] = None,
        num_epochs: int = 50,
        batch_size: int = 64,
        patience: int = 10,
    ):
        if 'trajectories' in train_data:
            X_all, y_all = self.prepare_data(train_data['trajectories'])
        else:
            X_all, y_all = self.prepare_eval_data(train_data['data'])
        
        logger.info(f"Training samples: {len(X_all)} (Easy: {int(y_all.sum())}, Hard: {len(y_all) - int(y_all.sum())})")
        
        if val_data is None:
            indices = np.arange(len(X_all))
            try:
                train_idx, val_idx = train_test_split(indices, test_size=0.2, stratify=y_all, random_state=42)
                X_train, y_train = X_all[train_idx], y_all[train_idx]
                X_val, y_val = X_all[val_idx], y_all[val_idx]
                logger.info(f"Auto-split data: Train {len(X_train)}, Val {len(X_val)}")
            except ValueError:
                X_train, y_train = X_all, y_all
                X_val, y_val = None, None
                logger.warning("Could not split validation set (too few samples or extreme imbalance).")
        else:
            X_train, y_train = X_all, y_all
            X_val, y_val = self.prepare_eval_data(val_data['data'])
        
        n_easy = (y_train == 1).sum().item()
        n_hard = (y_train == 0).sum().item()
        total = len(y_train)
        
        if n_hard > 0 and n_easy > 0:
            weight_easy = len(y_train) / (2 * n_easy)
            weight_hard = len(y_train) / (2 * n_hard)
            class_weights = torch.tensor([weight_hard, weight_easy], device=self.device)
            logger.info(f"Class weights - Easy: {weight_easy:.2f}, Hard: {weight_hard:.2f}")
        else:
            class_weights = None
            logger.warning("Extreme imbalance or single class detected. No weights applied.")

        train_dataset = TensorDataset(X_train, y_train)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        best_auc = 0.0
        best_state = None
        patience_counter = 0
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=num_epochs, eta_min=1e-6
        )
        
        best_mcc = -1.0
        last_loss = 0
        last_acc = 0
        
        for epoch in range(num_epochs):
            self.model.train()
            total_loss = 0.0
            
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device, dtype=torch.bfloat16)
                batch_y = batch_y.to(self.device, dtype=torch.float32)
                
                logits = self.model(batch_x).squeeze(-1)
                
                if class_weights is not None:
                    weights = torch.where(batch_y > 0.5, class_weights[1], class_weights[0])
                    loss = F.binary_cross_entropy_with_logits(logits, batch_y, weight=weights)
                else:
                    loss = F.binary_cross_entropy_with_logits(logits, batch_y)
                
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
            
            avg_loss = total_loss / len(train_loader)
            last_loss = total_loss
            last_acc = avg_loss
            
            if X_val is not None:
                auc, f1, mcc, balanced_acc = self._evaluate_metrics(X_val, y_val)
                
                monitor_score = mcc 
                
                if monitor_score > best_mcc:
                    best_mcc = monitor_score
                    best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                    patience_counter = 0
                    logger.info(f"Epoch {epoch+1} - New Best! MCC: {mcc:.4f} (B.Acc: {balanced_acc:.4f})")
                else:
                    patience_counter += 1

                if patience_counter >= patience:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    break
        
        if best_state:
            self.model.load_state_dict(best_state)
            logger.info(f"Restored best model with MCC: {best_mcc:.4f}")
            
        logger.info(f"Loss: {last_loss:.4f} | Acc: {last_acc:.4f}")
    
    @torch.no_grad()
    def _evaluate_metrics(self, X: torch.Tensor, y: torch.Tensor):
        self.model.eval()
        X = X.to(self.device, dtype=torch.bfloat16)
        logits = self.model(X).squeeze(-1).cpu().float()
        probs = torch.sigmoid(logits).numpy()
        preds = (probs > 0.5).astype(int)
        labels = y.numpy().astype(int)
        
        from sklearn.metrics import roc_auc_score, f1_score, matthews_corrcoef, balanced_accuracy_score
        
        try:
            auc = roc_auc_score(labels, probs)
        except:
            auc = 0.5
            
        f1 = f1_score(labels, preds, average='macro')
        mcc = matthews_corrcoef(labels, preds)
        b_acc = balanced_accuracy_score(labels, preds)
        
        return auc, f1, mcc, b_acc
    
    @torch.no_grad()
    def _evaluate(self, X: torch.Tensor, y: torch.Tensor) -> Tuple[float, float]:
        self.model.eval()
        
        X = X.to(self.device)
        logits = self.model(X).squeeze(-1).cpu()
        probs = torch.sigmoid(logits).numpy()
        labels = y.numpy()
        
        from sklearn.metrics import roc_auc_score, f1_score
        
        auc = roc_auc_score(labels, probs)
        
        # F1 with optimal threshold
        best_f1 = 0.0
        for thresh in np.linspace(0.1, 0.9, 20):
            preds = (probs > thresh).astype(int)
            f1 = f1_score(labels.astype(int), preds, average='macro')
            best_f1 = max(best_f1, f1)
        
        return auc, best_f1
    
    def find_threshold(self, val_data: Dict) -> float:
        X_val, y_val = self.prepare_eval_data(val_data['eval_data'])
        
        self.model.eval()
        with torch.no_grad():
            X = X_val.to(self.device)
            logits = self.model(X).squeeze(-1).cpu()
            probs = torch.sigmoid(logits).numpy()
        
        labels = y_val.numpy()
        
        from sklearn.metrics import f1_score
        
        best_thresh, best_f1 = 0.5, 0.0
        for thresh in np.linspace(0.1, 0.9, 50):
            preds = (probs > thresh).astype(int)
            f1 = f1_score(labels.astype(int), preds, average='macro')
            if f1 > best_f1:
                best_f1 = f1
                best_thresh = thresh
        
        logger.info(f"Optimal threshold: {best_thresh:.4f} (F1: {best_f1:.4f})")
        return best_thresh
    
    def get_estimator(self, threshold: float) -> 'DifficultyEstimator':
        return DifficultyEstimator(self.model, threshold, self.device)
    
    def save(self, path: str):
        Path(path).mkdir(parents=True, exist_ok=True)
        torch.save({
            'model': self.model.state_dict(),
            'history': self.history,
            'hidden_dim': self.hidden_dim,
        }, f"{path}/checkpoint.pt")
        logger.info(f"Saved to {path}")
    
    def load(self, path: str):
        ckpt = torch.load(f"{path}/checkpoint.pt", map_location=self.device)
        self.model.load_state_dict(ckpt['model'])
        self.history = ckpt.get('history', {})


class DifficultyEstimator:
    def __init__(self, model: nn.Module, threshold: float = 0.5, device: str = "cuda"):
        self.model = model.to(device)
        self.threshold = threshold
        self.device = device
    
    @torch.no_grad()
    def estimate(self, hidden_state: torch.Tensor) -> Tuple[float, str]:
        self.model.eval()
        h = hidden_state.to(self.device)
        if h.dim() == 1:
            h = h.unsqueeze(0)
        logit = self.model(h).squeeze()
        prob = torch.sigmoid(logit).item()
        return prob, "Easy" if prob > self.threshold else "Hard"
    
    @torch.no_grad()
    def batch_estimate(self, hidden_states: torch.Tensor) -> Tuple[np.ndarray, List[str]]:
        self.model.eval()
        logits = self.model(hidden_states.to(self.device)).squeeze(-1)
        probs = torch.sigmoid(logits).float().cpu().numpy()
        difficulties = ["Easy" if p > self.threshold else "Hard" for p in probs]
        return probs, difficulties

class Evaluator:
    def __init__(self, estimator: DifficultyEstimator):
        self.estimator = estimator
    
    def evaluate(self, eval_data: List[Dict]) -> EvaluationResults:
        h0_list = [item['h0'] for item in eval_data]
        labels = np.array([1 if item['is_easy'] else 0 for item in eval_data])
        
        hidden = torch.stack(h0_list).to(dtype=torch.bfloat16)
        probs, difficulties = self.estimator.batch_estimate(hidden)
        preds = np.array([1 if d == "Easy" else 0 for d in difficulties])
        
        from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
        
        roc_auc = roc_auc_score(labels, probs)
        macro_f1 = f1_score(labels, preds, average='macro')
        
        easy_mask = labels == 1
        hard_mask = labels == 0
        
        easy_acc = accuracy_score(labels[easy_mask], preds[easy_mask]) if easy_mask.sum() > 0 else 0
        hard_acc = accuracy_score(labels[hard_mask], preds[hard_mask]) if hard_mask.sum() > 0 else 0
        
        return EvaluationResults(
            roc_auc=roc_auc,
            macro_f1=macro_f1,
            easy_accuracy=easy_acc,
            hard_accuracy=hard_acc,
            threshold=self.estimator.threshold,
            total_samples=len(eval_data),
            easy_samples=int(easy_mask.sum()),
            hard_samples=int(hard_mask.sum())
        )
    
    def print_results(self, r: EvaluationResults):
        print("\n" + "="*55)
        print("  Difficulty Estimation Results")
        print("="*55)
        print(f"  Samples: {r.total_samples} (Easy: {r.easy_samples}, Hard: {r.hard_samples})")
        print("-"*55)
        print(f"  ROC-AUC:   {r.roc_auc:.4f}")
        print(f"  Macro-F1:  {r.macro_f1:.4f}")
        print(f"  Easy Acc:  {r.easy_accuracy:.4f}")
        print(f"  Hard Acc:  {r.hard_accuracy:.4f}")
        print(f"  Threshold: {r.threshold:.4f}")
        print("="*55 + "\n")


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Step 3: Train (v2 - Direct Classification)")
    parser.add_argument("--size", type=str, default='7B')
    parser.add_argument("--dataset", type=str, default="gsm8k", 
                        choices=['gsm8k', 'math', 'csqa', 'commonsense_qa', 'hellaswag', 'arc', 'arc_challenge', 'arc_easy'])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    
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
    
    hidden_dims = {
        '0.5B': 896,
        '1.5B': 1536,
        '3B': 2048,
        '7B': 3584,
    }
    
    size = args.size
    for idx in range(num_layers[size]):
        input_path = f"/path/{dataset_name}/{size}/pool_h0s/{idx}.pt"
        output_path = f"/path/{dataset_name}/{size}/simple_models/{idx}"
        
        logger.info(f"Loading data from {input_path}...")
        train_data = torch.load(input_path)
        
        logger.info(f"Training for {dataset_name} - layer {idx}...")
        trainer = DirectClassificationTrainer(
            hidden_dim=hidden_dims[size],
            lr=args.lr,
        )
        
        trainer.train(
            train_data=train_data,
            val_data=None,
            num_epochs=args.epochs,
            batch_size=args.batch_size,
            patience=args.patience,
        )
        
        threshold = 0.5

        trainer.save(output_path)
        
        with open(f"{output_path}/config.json", 'w') as f:
            json.dump({
                'threshold': threshold,
                'hidden_dim': hidden_dims[size],
            }, f, indent=2)


if __name__ == "__main__":
    main()