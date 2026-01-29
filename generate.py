import json
import argparse
import re
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional
from tqdm import tqdm
import torch
import logging
import os

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_gsm8k(split: str = "train") -> List[Dict]:
    from datasets import load_dataset
    
    logger.info(f"Loading GSM8K {split}...")
    dataset = load_dataset("openai/gsm8k", "main", split=split)
    
    questions = []
    for idx, item in enumerate(dataset):
        match = re.search(r'####\s*(.+?)$', item['answer'], re.MULTILINE)
        answer = match.group(1).strip().replace(',', '') if match else ""
        
        questions.append({
            "id": f"gsm8k_{split}_{idx}",
            "question": item['question'],
            "ground_truth": answer,
            "task_type": "math",
        })
    
    logger.info(f"Loaded {len(questions)} questions")
    return questions


def extract_boxed_answer(solution: str) -> str:
    idx = solution.rfind('\\boxed')
    if idx == -1:
        return ""
    
    start = solution.find('{', idx)
    if start == -1:
        return ""
    
    depth = 0
    for i, char in enumerate(solution[start:], start):
        if char == '{':
            depth += 1
        elif char == '}':
            depth -= 1
            if depth == 0:
                return solution[start+1:i]
    
    return ""


def load_competition_math(split: str = "train", exclude_math500: bool = True) -> List[Dict]:
    from datasets import load_dataset
    
    logger.info(f"Loading competition_math {split}...")
    dataset = load_dataset("qwedsacf/competition_math", split=split)
    
    math500_problems = set()
    if exclude_math500:
        logger.info("Loading MATH-500 for deduplication...")
        math500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
        for item in math500:
            normalized = ' '.join(item['problem'].split())
            math500_problems.add(normalized)
        logger.info(f"Loaded {len(math500_problems)} MATH-500 problems for exclusion")
    
    questions = []
    excluded_count = 0
    
    for idx, item in enumerate(dataset):
        problem_normalized = ' '.join(item['problem'].split())
        
        if exclude_math500 and problem_normalized in math500_problems:
            excluded_count += 1
            continue
        
        answer = extract_boxed_answer(item['solution'])
        
        questions.append({
            "id": f"competition_math_{split}_{idx}",
            "question": item['problem'],
            "ground_truth": answer,
            "solution": item['solution'],
            "task_type": "math",
        })
    
    logger.info(f"Loaded {len(questions)} questions (excluded {excluded_count} overlapping with MATH-500)")
    return questions


def load_math500() -> List[Dict]:
    from datasets import load_dataset
    
    logger.info("Loading MATH-500 test set...")
    dataset = load_dataset("HuggingFaceH4/MATH-500", split="test")
    
    questions = []
    for idx, item in enumerate(dataset):
        questions.append({
            "id": item.get('id', f"math500_{idx}"),
            "question": item['problem'],
            "ground_truth": item['answer'],
            "solution": item['solution'],
            "subject": item.get('subject', ''),
            "level": item.get('level', 0),
            "task_type": "math",
        })
    
    logger.info(f"Loaded {len(questions)} MATH-500 questions")
    return questions


def load_aime(split: str = "train", years: Optional[List[int]] = None) -> List[Dict]:
    from datasets import load_dataset
    
    questions = []
    
    if split == "test":
        logger.info("Loading AIME 2025 (test set)...")
        dataset = load_dataset("MathArena/aime_2025", split="train")
        
        for idx, item in enumerate(dataset):
            answer = str(item.get('answer', ''))
            
            questions.append({
                "id": f"aime_2025_{idx}",
                "question": item['problem'],
                "ground_truth": answer,
                "year": 2025,
                "task_type": "math",
            })
        
        logger.info(f"Loaded {len(questions)} AIME 2025 questions")
    
    else:
        logger.info("Loading AIME 1983-2024 dataset...")
        dataset = load_dataset("gneubig/aime-1983-2024", split="train")
        
        if years is None:
            years = [2020, 2021, 2022, 2023, 2024]
        
        logger.info(f"Filtering for years: {years}")
        
        for idx, item in enumerate(dataset):
            year = item.get('Year', item.get('year', 0))
            
            if year not in years:
                continue
            answer = str(item.get('Answer', item.get('answer', '')))
            
            problem = item.get('Problem', item.get('problem', ''))
            
            questions.append({
                "id": f"aime_{year}_{item.get('Problem ID', item.get('problem_id', idx))}",
                "question": problem,
                "ground_truth": answer,
                "year": year,
                "problem_id": item.get('Problem ID', item.get('problem_id', idx)),
                "task_type": "math",
            })
        
        logger.info(f"Loaded {len(questions)} AIME questions from years {years}")
    
    return questions


def load_arc_challenge(split: str = "train") -> List[Dict]:
    from datasets import load_dataset
    
    logger.info(f"Loading ARC-Challenge {split}...")
    dataset = load_dataset("allenai/ai2_arc", "ARC-Challenge", split=split)
    
    questions = []
    for idx, item in enumerate(dataset):
        choices = item['choices']
        choice_texts = choices['text']
        choice_labels = choices['label']
        
        formatted_choices = [
            f"{label}. {text}" 
            for label, text in zip(choice_labels, choice_texts)
        ]
        
        answer_key = item['answerKey']
        answer_idx = choice_labels.index(answer_key) if answer_key in choice_labels else 0
        answer_text = choice_texts[answer_idx]
        
        questions.append({
            "id": item.get('id', f"arc_challenge_{split}_{idx}"),
            "question": item['question'],
            "choices": formatted_choices,
            "choice_labels": choice_labels,
            "choice_texts": choice_texts,
            "ground_truth": answer_key,
            "ground_truth_text": answer_text,
            "task_type": "mcq",
        })
    
    logger.info(f"Loaded {len(questions)} ARC-Challenge questions")
    return questions

def load_arc_easy(split: str = "train") -> List[Dict]:
    from datasets import load_dataset
    
    logger.info(f"Loading ARC-Challenge {split}...")
    dataset = load_dataset("allenai/ai2_arc", "ARC-Easy", split=split)
    
    questions = []
    for idx, item in enumerate(dataset):
        choices = item['choices']
        choice_texts = choices['text']
        choice_labels = choices['label']
        
        formatted_choices = [
            f"{label}. {text}" 
            for label, text in zip(choice_labels, choice_texts)
        ]
        
        answer_key = item['answerKey']
        answer_idx = choice_labels.index(answer_key) if answer_key in choice_labels else 0
        answer_text = choice_texts[answer_idx]
        
        questions.append({
            "id": item.get('id', f"arc_challenge_{split}_{idx}"),
            "question": item['question'],
            "choices": formatted_choices,
            "choice_labels": choice_labels,
            "choice_texts": choice_texts,
            "ground_truth": answer_key,
            "ground_truth_text": answer_text,
            "task_type": "mcq",
        })
    
    logger.info(f"Loaded {len(questions)} ARC-Easy questions")
    return questions


def load_commonsense_qa(split: str = "train") -> List[Dict]:
    from datasets import load_dataset
    
    logger.info(f"Loading CommonsenseQA {split}...")
    dataset = load_dataset("tau/commonsense_qa", split=split)
    
    questions = []
    for idx, item in enumerate(dataset):
        choices = item['choices']
        choice_texts = choices['text']
        choice_labels = choices['label']  # ['A', 'B', 'C', 'D', 'E']
        
        formatted_choices = [
            f"{label}. {text}"
            for label, text in zip(choice_labels, choice_texts)
        ]
        
        answer_key = item.get('answerKey', '')
        if answer_key and answer_key in choice_labels:
            answer_idx = choice_labels.index(answer_key)
            answer_text = choice_texts[answer_idx]
        else:
            answer_idx = -1
            answer_text = ""
        
        questions.append({
            "id": item.get('id', f"commonsense_qa_{split}_{idx}"),
            "question": item['question'],
            "choices": formatted_choices,
            "choice_labels": choice_labels,
            "choice_texts": choice_texts,
            "ground_truth": answer_key,
            "ground_truth_text": answer_text,
            "question_concept": item.get('question_concept', ''),
            "task_type": "mcq",
        })
    
    logger.info(f"Loaded {len(questions)} CommonsenseQA questions")
    return questions


def _preprocess_hellaswag_text(text: str) -> str:
    text = text.replace(" [title]", ". ")
    text = re.sub(r'\[.*?\]', '', text)
    text = text.replace("  ", " ")
    return text.strip()


def load_hellaswag(split: str = "train") -> List[Dict]:
    from datasets import load_dataset
    
    if split == 'test':
        split = 'validation'
        
    logger.info(f"Loading HellaSwag {split}...")
    dataset = load_dataset("Rowan/hellaswag", split=split)
    
    questions = []
    for idx, item in enumerate(dataset):
        activity = _preprocess_hellaswag_text(item['activity_label'])
        ctx_a = _preprocess_hellaswag_text(item['ctx_a'])
        ctx_b = _preprocess_hellaswag_text(item['ctx_b'])
        
        context = f"{activity}: {ctx_a} {ctx_b.capitalize()}"
        
        endings = [_preprocess_hellaswag_text(e) for e in item['endings']]
        choice_labels = ["A", "B", "C", "D"]
        
        formatted_choices = [
            f"{label}. {text}"
            for label, text in zip(choice_labels, endings)
        ]
        
        label_str = item['label']
        if label_str and label_str.isdigit():
            answer_idx = int(label_str)
            answer_key = choice_labels[answer_idx]
            answer_text = endings[answer_idx]
        else:
            answer_idx = -1
            answer_key = ""
            answer_text = ""
        
        questions.append({
            "id": f"hellaswag_{split}_{item['ind']}",
            "question": context,
            "choices": formatted_choices,
            "choice_labels": choice_labels,
            "choice_texts": endings,
            "ground_truth": answer_key,
            "ground_truth_text": answer_text,
            "activity_label": activity,
            "source_id": item['source_id'],
            "task_type": "mcq",
        })
    
    logger.info(f"Loaded {len(questions)} HellaSwag questions")
    return questions


def load_hotpotqa(
    split: str = "train",
    include_context: bool = True,
    max_context_paragraphs: Optional[int] = None,
    question_type: Optional[str] = None,
    difficulty: Optional[str] = None,
) -> List[Dict]:
    from datasets import load_dataset
    
    logger.info(f"Loading HotpotQA distractor {split}...")
    dataset = load_dataset("hotpotqa/hotpot_qa", "distractor", split=split)
    
    questions = []
    filtered_count = 0
    
    for idx, item in enumerate(dataset):
        q_type = item.get('type', '')
        if question_type and q_type != question_type:
            filtered_count += 1
            continue
        
        level = item.get('level', '')
        if difficulty and level != difficulty:
            filtered_count += 1
            continue
        
        question_data = {
            "id": item.get('id', f"hotpotqa_{split}_{idx}"),
            "question": item['question'],
            "ground_truth": item['answer'],
            "question_type": q_type,
            "level": level,
            "task_type": "qa",
        }
        
        if include_context:
            context_titles = item['context']['title']
            context_sentences = item['context']['sentences']
            
            paragraphs = []
            for title, sentences in zip(context_titles, context_sentences):
                paragraph_text = ' '.join(sentences)
                paragraphs.append({
                    "title": title,
                    "text": paragraph_text,
                })
            
            if max_context_paragraphs:
                paragraphs = paragraphs[:max_context_paragraphs]
            
            question_data["context"] = paragraphs
            
            context_str = "\n\n".join([
                f"[{p['title']}]\n{p['text']}" for p in paragraphs
            ])
            question_data["context_str"] = context_str
        
        if 'supporting_facts' in item:
            sf_titles = item['supporting_facts']['title']
            sf_sent_ids = item['supporting_facts']['sent_id']
            question_data["supporting_facts"] = [
                {"title": t, "sent_id": s} 
                for t, s in zip(sf_titles, sf_sent_ids)
            ]
        
        questions.append(question_data)
    
    if filtered_count > 0:
        logger.info(f"Filtered out {filtered_count} questions based on type/difficulty criteria")
    
    logger.info(f"Loaded {len(questions)} HotpotQA questions")
    return questions

def format_math_prompt(question: str) -> str:
    return f"{question} Please reason step by step, and put your final answer within \\boxed{{}}"


def format_mcq_prompt(question: str, choices: List[str]) -> str:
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


def format_qa_prompt(question: str, context: Optional[str] = None) -> str:
    if context:
        return f"""Answer the following question based on the provided context. Think step by step and provide a concise answer.

                Context:
                {context}

                Question: {question}

                Answer:"""
    else:
        return f"""Answer the following question. Think step by step and provide a concise answer.

                Question: {question}

                Answer:"""


def format_prompt(item: Dict) -> str:
    if item.get("task_type") == "mcq":
        return format_mcq_prompt(item["question"], item["choices"])
    elif item.get("task_type") == "qa":
        context = item.get("context_str", None)
        return format_qa_prompt(item["question"], context)
    else:
        return format_math_prompt(item["question"])


# =============================================================================
# Answer Extraction & Checking
# =============================================================================

def extract_pred_number(text: str) -> Optional[str]:
    start_marker = "\\boxed{"
    start_idx = text.find(start_marker)
    
    if start_idx == -1:
        return None
    
    content_start = start_idx + len(start_marker)
    balance = 1
    content_end = content_start
    
    while content_end < len(text) and balance > 0:
        char = text[content_end]
        if char == '{':
            balance += 1
        elif char == '}':
            balance -= 1
        if balance == 0:
            break
        content_end += 1

    return text[content_start:content_end]


def extract_answer_number(text: str) -> Optional[str]:
    if "####" in text:
        text = text.split("####")[-1]
    text = text.replace(',', '')
    numbers = re.findall(r'-?\d+\.?\d*', text)
    if numbers:
        return str(numbers[-1])
    return None


def extract_mcq_answer(text: str) -> Optional[str]:
    text = text.strip().upper()
    
    if text in ["A", "B", "C", "D", "E"]:
        return text
    
    match = re.search(r'(?:answer|choice)\s*(?:is|:)\s*\(?([ABCDE])\)?', text, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    
    match = re.search(r'(?:^|\s|\()([ABCDE])(?:\)|\.|\s|$)', text)
    if match:
        return match.group(1).upper()
    match = re.search(r'\b([ABCDE])\b', text)
    if match:
        return match.group(1).upper()
    
    return None


def normalize_answer(s: str) -> str:
    import string
    
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)
    
    def white_space_fix(text):
        return ' '.join(text.split())
    
    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)
    
    def lower(text):
        return text.lower()
    
    return white_space_fix(remove_articles(remove_punc(lower(s))))


def extract_qa_answer(text: str) -> str:
    text = text.strip()
    
    match = re.search(r'(?:the\s+)?answer\s*(?:is|:)\s*(.+?)(?:\.|$)', text, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    
    first_line = text.split('\n')[0].strip()
    
    first_sentence = first_line.split('.')[0].strip()
    
    if len(first_sentence) > 100:
        return first_sentence
    
    return first_line if len(first_line) < 200 else first_sentence


def is_correct_qa(prediction: str, ground_truth: str) -> bool:
    pred_answer = extract_qa_answer(prediction)
    
    pred_normalized = normalize_answer(pred_answer)
    gt_normalized = normalize_answer(ground_truth)
    
    if pred_normalized == gt_normalized:
        return True
    
    if gt_normalized in pred_normalized:
        return True
    
    if len(pred_normalized) >= 2 and pred_normalized in gt_normalized:
        return True
    
    return False


def compute_f1_score(prediction: str, ground_truth: str) -> float:
    pred_answer = extract_qa_answer(prediction)
    
    pred_tokens = normalize_answer(pred_answer).split()
    gt_tokens = normalize_answer(ground_truth).split()
    
    if not pred_tokens or not gt_tokens:
        return 0.0
    
    common = set(pred_tokens) & set(gt_tokens)
    
    if not common:
        return 0.0
    
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(gt_tokens)
    
    f1 = 2 * precision * recall / (precision + recall)
    return f1


def is_correct_math(prediction: str, ground_truth: str) -> bool:
    pred_num = extract_pred_number(prediction)
    gt_num = extract_answer_number(ground_truth)
    
    if pred_num is None or gt_num is None:
        return False
    
    if pred_num.strip() == gt_num.strip():
        return True
    
    try:
        p = float(pred_num.replace(',', ''))
        g = float(gt_num.replace(',', ''))
        return abs(p - g) < 1e-5
    except:
        return False


def is_correct_aime(prediction: str, ground_truth: str) -> bool:
    pred_num = extract_pred_number(prediction)
    
    if pred_num is None:
        return False
    
    try:
        pred_clean = re.sub(r'[^\d]', '', pred_num)
        if not pred_clean:
            return False
        pred_int = int(pred_clean)
        
        gt_clean = re.sub(r'[^\d]', '', str(ground_truth))
        if not gt_clean:
            return False
        gt_int = int(gt_clean)
        
        return pred_int == gt_int
    except:
        return False


def is_correct_mcq(prediction: str, ground_truth: str) -> bool:
    """MCQ 정답 확인"""
    pred = extract_mcq_answer(prediction)
    gt = ground_truth.strip().upper()
    
    if pred is None:
        return False
    
    return pred == gt


def is_correct(response: str, item: Dict) -> bool:
    """task_type에 따라 정답 확인"""
    if item.get("task_type") == "mcq":
        return is_correct_mcq(response, item["ground_truth"])
    elif item.get("task_type") == "qa":
        return is_correct_qa(response, item["ground_truth"])
    elif item.get("task_type") == "aime":
        return is_correct_aime(response, item["ground_truth"])
    else:
        return is_correct_math(response, item["ground_truth"])


def extract_answer(response: str, item: Dict) -> Optional[str]:
    """task_type에 따라 정답 추출"""
    if item.get("task_type") == "mcq":
        return extract_mcq_answer(response)
    elif item.get("task_type") == "qa":
        return extract_qa_answer(response)
    else:
        return extract_pred_number(response)


def generate_with_vllm(
    model_name: str,
    questions: List[Dict],
    num_rollouts: int = 3,
    max_tokens: int = 512,
    temperature: float = 0.7,
    tensor_parallel_size: int = 1,
    batch_size: int = 256,
) -> List[Dict]:
    
    from vllm import LLM, SamplingParams
    
    logger.info(f"Loading vLLM model: {model_name}")
    llm = LLM(
        model=model_name,
        tensor_parallel_size=tensor_parallel_size,
        trust_remote_code=True,
        gpu_memory_utilization=0.9,
    )
    
    sampling_params = SamplingParams(
        n=num_rollouts,
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=0.95,
    )
    
    prompts = [format_prompt(q) for q in questions]
    
    logger.info(f"Generating {len(prompts)} x {num_rollouts} = {len(prompts) * num_rollouts} responses...")
    
    all_outputs = []
    for i in tqdm(range(0, len(prompts), batch_size), desc="Generating"):
        batch_prompts = prompts[i:i+batch_size]
        outputs = llm.generate(batch_prompts, sampling_params)
        all_outputs.extend(outputs)
    
    results = []
    for q, output in zip(questions, all_outputs):
        rollouts = []
        correct_count = 0
        f1_scores = []
        
        for resp in output.outputs:
            response_text = resp.text
            pred_answer = extract_answer(response_text, q)
            correct = is_correct(response_text, q)
            
            if correct:
                correct_count += 1
            
            rollout_data = {
                "response": response_text,
                "predicted_answer": pred_answer,
                "is_correct": correct,
            }
            
            if q.get("task_type") == "qa":
                f1 = compute_f1_score(response_text, q["ground_truth"])
                rollout_data["f1_score"] = f1
                f1_scores.append(f1)
            
            rollouts.append(rollout_data)
        
        is_easy = (correct_count == num_rollouts)
        
        result = {
            "id": q['id'],
            "question": q['question'],
            "ground_truth": q['ground_truth'],
            "task_type": q.get('task_type', 'math'),
            "rollouts": rollouts,
            "correct_count": correct_count,
            "is_easy": is_easy,
        }
        
        if q.get("task_type") == "qa" and f1_scores:
            result["avg_f1_score"] = sum(f1_scores) / len(f1_scores)
        
        if q.get('task_type') == 'mcq':
            result['choices'] = q.get('choices', [])
            result['ground_truth_text'] = q.get('ground_truth_text', '')
        
        if q.get('task_type') == 'qa':
            if 'question_type' in q:
                result['question_type'] = q['question_type']
            if 'supporting_facts' in q:
                result['supporting_facts'] = q['supporting_facts']
        
        for key in ['subject', 'level', 'activity_label', 'source_id', 'question_concept', 'year', 'problem_id']:
            if key in q:
                result[key] = q[key]
        
        results.append(result)
    
    return results


def generate_with_hf(
    model_name: str,
    questions: List[Dict],
    num_rollouts: int = 3,
    max_tokens: int = 512,
    temperature: float = 0.7,
) -> List[Dict]:
    
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    logger.info(f"Loading HF model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    
    results = []
    
    for q in tqdm(questions, desc="Generating"):
        prompt = format_prompt(q)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
        rollouts = []
        correct_count = 0
        f1_scores = []
        
        for _ in range(num_rollouts):
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    do_sample=True,
                    top_p=0.95,
                    pad_token_id=tokenizer.pad_token_id,
                )
            
            response_text = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
            pred_answer = extract_answer(response_text, q)
            correct = is_correct(response_text, q)
            
            if correct:
                correct_count += 1
            
            rollout_data = {
                "response": response_text,
                "predicted_answer": pred_answer,
                "is_correct": correct,
            }
            
            if q.get("task_type") == "qa":
                f1 = compute_f1_score(response_text, q["ground_truth"])
                rollout_data["f1_score"] = f1
                f1_scores.append(f1)
            
            rollouts.append(rollout_data)
        
        is_easy = (correct_count == num_rollouts)
        
        result = {
            "id": q['id'],
            "question": q['question'],
            "ground_truth": q['ground_truth'],
            "task_type": q.get('task_type', 'math'),
            "rollouts": rollouts,
            "correct_count": correct_count,
            "is_easy": is_easy,
        }
        
        # QA 태스크의 경우 평균 F1 점수 추가
        if q.get("task_type") == "qa" and f1_scores:
            result["avg_f1_score"] = sum(f1_scores) / len(f1_scores)
        
        if q.get('task_type') == 'mcq':
            result['choices'] = q.get('choices', [])
            result['ground_truth_text'] = q.get('ground_truth_text', '')
        
        # HotpotQA 추가 필드
        if q.get('task_type') == 'qa':
            if 'question_type' in q:
                result['question_type'] = q['question_type']
            if 'supporting_facts' in q:
                result['supporting_facts'] = q['supporting_facts']
        
        for key in ['subject', 'level', 'activity_label', 'source_id', 'question_concept', 'year', 'problem_id']:
            if key in q:
                result[key] = q[key]
        
        results.append(result)
    
    return results



def load_dataset_by_name(
    dataset_name: str,
    split: str = "train",
    **kwargs
) -> List[Dict]:
    dataset_name = dataset_name.lower()
    
    if dataset_name == "gsm8k":
        return load_gsm8k(split)
    
    elif dataset_name == "math" or dataset_name == "competition_math":
        return load_competition_math(split, exclude_math500=kwargs.get('exclude_math500', True))
    
    elif dataset_name == "math500":
        return load_math500()
    
    elif dataset_name == "aime":
        return load_aime(split, years=kwargs.get('aime_years'))
    
    elif dataset_name == "arc" or dataset_name == "arc_challenge":
        return load_arc_challenge(split)
    
    elif dataset_name == "arc_easy":
        return load_arc_easy(split)
    
    elif dataset_name == "mmlu":
        return load_mmlu(
            split=split,
            subjects=kwargs.get('subjects'),
            category=kwargs.get('category'),
            max_samples_per_subject=kwargs.get('max_samples_per_subject')
        )
    
    elif dataset_name == "hellaswag":
        return load_hellaswag(split)
    
    elif dataset_name == "commonsense_qa" or dataset_name == "csqa":
        return load_commonsense_qa(split)
    
    elif dataset_name == "hotpotqa" or dataset_name == "hotpot_qa":
        return load_hotpotqa(
            split=split,
            include_context=kwargs.get('include_context', True),
            max_context_paragraphs=kwargs.get('max_context_paragraphs'),
            question_type=kwargs.get('question_type'),
            difficulty=kwargs.get('difficulty'),
        )
    
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}. "
                        f"Available: gsm8k, math, math500, aime, arc, arc_easy, mmlu, "
                        f"hellaswag, commonsense_qa, hotpotqa")


def main():
    parser = argparse.ArgumentParser(description="Generate rollouts for various benchmarks")
    
    parser.add_argument("--dataset", type=str, default="gsm8k",
                       choices=["gsm8k", "math", "math500", "aime", "arc", "arc_easy", 
                               "mmlu", "hellaswag", "commonsense_qa", "csqa", "hotpotqa"],
                       help="Dataset to use")
    parser.add_argument("--split", type=str, default="train",
                       choices=["train", "test", "validation"],
                       help="Dataset split")
    
    parser.add_argument("--aime_years", type=int, nargs="+", default=None,
                       help="Specific years for AIME train split (default: 2020-2024)")
    
    parser.add_argument("--mmlu_category", type=str, default=None,
                       choices=["STEM", "Humanities", "Social_Sciences", "Other"],
                       help="MMLU category filter")
    parser.add_argument("--mmlu_max_per_subject", type=int, default=None,
                       help="Max samples per MMLU subject")
    
    parser.add_argument("--hotpotqa_no_context", action="store_true",
                       help="Exclude context paragraphs from HotpotQA (closed-book setting)")
    parser.add_argument("--hotpotqa_max_paragraphs", type=int, default=None,
                       help="Max number of context paragraphs for HotpotQA")
    parser.add_argument("--hotpotqa_type", type=str, default=None,
                       choices=["comparison", "bridge"],
                       help="Filter HotpotQA by question type")
    parser.add_argument("--hotpotqa_difficulty", type=str, default=None,
                       choices=["easy", "medium", "hard"],
                       help="Filter HotpotQA by difficulty level")
    
    parser.add_argument("--model", type=str, default=None,
                       help="Full model name (overrides --size and --is_math)")
    parser.add_argument("--size", type=str, default="7B",
                       help="Model size (0.5B, 1.5B, 3B, 7B, 14B, 32B, 72B)")
    parser.add_argument("--is_math", action="store_true",
                       help="Use Qwen Math model variant")
    
    parser.add_argument("--num_rollouts", type=int, default=3)
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--tp_size", type=int, default=None,
                       help="Tensor parallel size (default: all GPUs)")
    
    parser.add_argument("--output", type=str, default=None,
                       help="Output path (auto-generated if not specified)")
    parser.add_argument("--output_dir", type=str, default="",
                       help="Output directory")
    
    parser.add_argument("--use_hf", action="store_true",
                       help="Use HuggingFace instead of vLLM")
    
    args = parser.parse_args()

    if args.model:
        model_name = args.model
        model_short = model_name.split("/")[-1]
    else:
        if args.is_math:
            model_name = f"Qwen/Qwen2.5-Math-{args.size}-Instruct"
            model_short = f"Math_{args.size}"
        else:
            model_name = f"Qwen/Qwen2.5-{args.size}-Instruct"
            model_short = args.size
    
    tp_size = args.tp_size if args.tp_size else torch.cuda.device_count()
    
    if args.output:
        output_path = args.output
    else:
        dataset_suffix = args.dataset
        if args.dataset == "mmlu" and args.mmlu_category:
            dataset_suffix = f"mmlu_{args.mmlu_category}"
        if args.dataset == "aime" and args.aime_years:
            years_str = "_".join(map(str, args.aime_years))
            dataset_suffix = f"aime_{years_str}"
        if args.dataset == "hotpotqa":
            if args.hotpotqa_type:
                dataset_suffix = f"hotpotqa_{args.hotpotqa_type}"
            if args.hotpotqa_difficulty:
                dataset_suffix = f"{dataset_suffix}_{args.hotpotqa_difficulty}"
        
        output_path = os.path.join(
            args.output_dir,
            args.dataset,
            f"{args.split}_{dataset_suffix}_{model_short}_temp{int(args.temperature*10):02d}.json"
        )
    
    logger.info(f"\n{'='*60}")
    logger.info(f"Configuration")
    logger.info(f"{'='*60}")
    logger.info(f"Dataset: {args.dataset} ({args.split})")
    if args.dataset == "aime":
        if args.split == "train":
            years = args.aime_years if args.aime_years else [2020, 2021, 2022, 2023, 2024]
            logger.info(f"AIME Years: {years}")
        else:
            logger.info(f"AIME Years: 2025 (test)")
    if args.dataset == "hotpotqa":
        logger.info(f"HotpotQA include_context: {not args.hotpotqa_no_context}")
        if args.hotpotqa_max_paragraphs:
            logger.info(f"HotpotQA max_paragraphs: {args.hotpotqa_max_paragraphs}")
        if args.hotpotqa_type:
            logger.info(f"HotpotQA question_type: {args.hotpotqa_type}")
        if args.hotpotqa_difficulty:
            logger.info(f"HotpotQA difficulty: {args.hotpotqa_difficulty}")
    logger.info(f"Model: {model_name}")
    logger.info(f"Temperature: {args.temperature}")
    logger.info(f"Num rollouts: {args.num_rollouts}")
    logger.info(f"Output: {output_path}")
    logger.info(f"{'='*60}\n")
    
    questions = load_dataset_by_name(
        args.dataset,
        args.split,
        category=args.mmlu_category,
        max_samples_per_subject=args.mmlu_max_per_subject,
        aime_years=args.aime_years,

        include_context=not args.hotpotqa_no_context,
        max_context_paragraphs=args.hotpotqa_max_paragraphs,
        question_type=args.hotpotqa_type,
        difficulty=args.hotpotqa_difficulty,
    )
    
    if args.use_hf:
        results = generate_with_hf(
            model_name, questions, args.num_rollouts,
            args.max_tokens, args.temperature
        )
    else:
        results = generate_with_vllm(
            model_name, questions, args.num_rollouts,
            args.max_tokens, args.temperature, tp_size, args.batch_size
        )
    
    num_easy = sum(1 for r in results if r['is_easy'])
    num_hard = len(results) - num_easy
    total_correct = sum(r['correct_count'] for r in results)
    total_rollouts = len(results) * args.num_rollouts
    
    logger.info(f"\n{'='*60}")
    logger.info(f"Generation Complete!")
    logger.info(f"{'='*60}")
    logger.info(f"Dataset: {args.dataset}")
    logger.info(f"Total questions: {len(results)}")
    logger.info(f"Overall accuracy: {total_correct/total_rollouts:.2%}")
    logger.info(f"Easy (all correct): {num_easy} ({num_easy/len(results):.1%})")
    logger.info(f"Hard (some wrong): {num_hard} ({num_hard/len(results):.1%})")
    
    # QA 태스크의 경우 평균 F1 점수도 출력
    if args.dataset == "hotpotqa":
        avg_f1_scores = [r.get('avg_f1_score', 0) for r in results if 'avg_f1_score' in r]
        if avg_f1_scores:
            logger.info(f"Average F1 Score: {sum(avg_f1_scores)/len(avg_f1_scores):.4f}")
    
    # 저장
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump({
            "model": model_name,
            "dataset": args.dataset,
            "split": args.split,
            "num_rollouts": args.num_rollouts,
            "temperature": args.temperature,
            "total_questions": len(results),
            "accuracy": total_correct / total_rollouts,
            "num_easy": num_easy,
            "num_hard": num_hard,
            "data": results,
        }, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Saved to {output_path}")


if __name__ == "__main__":
    main()