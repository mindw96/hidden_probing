"""
step 1
"""
import torch
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any, Literal
from tqdm import tqdm
import logging
import os
from transformers import AutoModelForCausalLM, AutoTokenizer
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class HiddenStateExtractor:
    """Hidden state 추출 전용 클래스"""
    
    def __init__(self, tokenizer, model, layer: int, device: str = "cuda"):
        self.tokenizer = tokenizer
        self.model = model
        self.layer_index = layer
        self.tokenizer.padding_side = "left" 
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
    def format_prompt(self, question: str) -> str:
        return f"""Solve the following math problem step by step. At the end, provide the final numerical answer after "####".

                Question: {question}

                Solution: Let me solve this step by step.
                """
    
    @torch.no_grad()
    def extract_initial_hidden_state(self, question: str) -> torch.Tensor:
        prompt = self.format_prompt(question)
        
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024
        ).to(self.model.device)
        
        outputs = self.model(
            **inputs,
            output_hidden_states=True,
            return_dict=True
        )
        
        h0 = outputs.hidden_states[self.layer_index][0, -1, :].cpu()
        
        return h0
    
    @torch.no_grad()
    def batch_extract_initial_hidden_states(
        self,
        questions: List[str],
        batch_size: int = 16
    ) -> torch.Tensor:
        all_hidden = []
        
        for i in range(0, len(questions), batch_size):
            batch_q = questions[i:i+batch_size]
            prompts = [self.format_prompt(q) for q in batch_q]
            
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
            
            hidden = outputs.hidden_states[self.layer_index]

            mask = inputs['attention_mask'].unsqueeze(-1).expand(hidden.size()).float()
            sum_hidden = torch.sum(hidden * mask, 1)
            sum_mask = mask.sum(1)
            mean_h = (sum_hidden / sum_mask).cpu()
            
            all_hidden.append(mean_h)
        
        return torch.cat(all_hidden, dim=0)


def main():
    parser = argparse.ArgumentParser(description="Step 2: Extract hidden states")
    parser.add_argument("--size", type=str, default="7B")
    parser.add_argument("--dataset", type=str, default="gsm8k",
                       choices=["gsm8k", "math", "math500", "arc", "aime", "mmlu", "hellaswag", "commonsense_qa", "csqa", "arc_easy"],
                       help="Dataset to use")
    args = parser.parse_args()
    
    model_name = f"Qwen/Qwen2.5-{args.size}-Instruct"
    input_path = f"/path/data/{args.dataset}/train_{args.dataset}_{args.size}_temp07.json"
    batch_size = 16
    
    print(f"Loading responses from {input_path}")
    with open(input_path, 'r') as f:
        response_data = json.load(f)
    
    data = response_data['data']
    questions = [item['question'] for item in data]
    
    print(f"Loaded {len(data)} questions with responses")
    
    print(f"Loading model: {model_name}")
        
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left" 
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    hidden_dim = model.config.hidden_size
    num_layers = model.config.num_hidden_layers
    
    print(f"Model loaded. Hidden dim: {hidden_dim}, Num layers: {num_layers}")
    
    for idx in tqdm(range(num_layers+1)):
        extractor = HiddenStateExtractor(tokenizer, model, idx)

        print(f"Extracting {idx}layer")
        
        h0_tensor = extractor.batch_extract_initial_hidden_states(questions, batch_size)
    
        result = {
            "data": [
                {
                    "id": item['id'],
                    "h0": h0_tensor[i],
                    "is_easy": item['is_easy'],
                    "question": item['question'],
                }
                for i, item in enumerate(data)
            ],
            "layer": idx,
        }

        output_path = f"/path/{args.dataset}/{args.size}/pool_h0s/{idx}.pt"
        torch.save(result, output_path)
        
        print(f"Saved to {output_path}")

if __name__ == "__main__":
    main()