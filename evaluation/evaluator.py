import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "2,0"
# os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
# os.environ["TOKENIZERS_PARALLELISM"] = "false"  # Add token tokenizer parallelism limit
import torch
from vllm import LLM, SamplingParams
import json
import sys
import struct
import time
import numpy as np
from typing import List, Dict, Tuple
from tqdm import tqdm
import copy
import pandas as pd
import gc

class MMLU_acc_Evaluator:
    def __init__(self, model):
        print(f"Loading model...")
        self.model = model
        self.sampling_params = SamplingParams(
            temperature=0.1,
            top_p=0.95,
            max_tokens=5
        )
        
    def process_csv_row(self, row: pd.Series) -> Tuple[str, Dict[str, str], str]:
        question = row[0]
        choices = {
            'A': row[1], 'B': row[2], 'C': row[3], 'D': row[4]
        }
        correct_answer = row[5]
        return question, choices, correct_answer
        
    def create_prompt(self, subject_name: str, question: str, choices: Dict[str, str]) -> str:
        prompt = f'There is a single choice question about {subject_name.replace("_val", " ").replace("_", " ")}. Answer the question by replying A, B, C or D.'
        prompt += f"Question: {question}\n"
        prompt += f"A. {choices['A']}\nB. {choices['B']}\nC. {choices['C']}\nD. {choices['D']}\n"
        prompt += "Answer: "
        return prompt
    
    def evaluate_subject(self, subject_name: str, csv_path: str, batch_size: int = 16) -> Dict:
        df = pd.read_csv(csv_path, header=None)
        results = {'correct': 0, 'total': 0, 'predictions': []}
        
        for i in tqdm(range(0, len(df), batch_size)):
            batch_df = df.iloc[i:i+batch_size]
            prompts = []
            batch_data = []
            for _, row in batch_df.iterrows():
                question, choices, correct = self.process_csv_row(row)
                prompt = self.create_prompt(subject_name, question, choices)
                prompts.append(prompt)
                batch_data.append((question, correct))
            
            outputs = self.model.generate(prompts, self.sampling_params)
            
            for j, output in enumerate(outputs):
                try:
                    pred = output.outputs[0].text.strip()[0].upper()
                    if pred not in ['A', 'B', 'C', 'D']:
                        pred = 'INVALID'
                except:
                    pred = 'INVALID'
                
                question, correct = batch_data[j]
                is_correct = (pred == correct)
                results['correct'] += int(is_correct)
                results['total'] += 1
                results['predictions'].append({
                    'question': question, 'prediction': pred, 'target': correct, 'correct': is_correct
                })
        
        results['accuracy'] = results['correct'] / results['total']
        return results

    def evaluate_all_subjects(self, model_path: str, data_dir: str, batch_size: int = 16):
        all_results = {}
        
        csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
        
        for csv_file in csv_files:
            subject_name = os.path.splitext(csv_file)[0]
            csv_path = os.path.join(data_dir, csv_file)
            results = self.evaluate_subject(subject_name, csv_path, batch_size)
            all_results[subject_name] = results
        
        total_correct = sum(res['correct'] for res in all_results.values())
        total_questions = sum(res['total'] for res in all_results.values())
        overall_accuracy = total_correct / total_questions
        
        return all_results, overall_accuracy


class AGIEval_acc_Evaluator:
    def __init__(self, model):
        print("Loading model...")
        self.model = model
        self.sampling_params = SamplingParams(
            temperature=0,
            top_p=0.95,
            max_tokens=5
        )

    def process_jsonl_row(self, item: dict) -> Tuple[str, Dict[str, str], str]:
        """Process a single data entry"""
        passage = item.get('passage', '')
        question = item['question']
        choices = {opt[1]: opt[3:] for opt in item['options']}  
        correct_answer = item['label']
        return passage, question, choices, correct_answer

    def create_prompt(self, passage: str, question: str, choices: Dict[str, str]) -> str:
        if passage:
            prompt = f"Please read the following passage and answer the question.\n\nPassage:\n{passage}\n\n"
        else:
            prompt = "Please answer the following question.\n\n"
            
        prompt += f"Question: {question}\n\n"
        prompt += "Options:\n"
        prompt += "\n".join([f"{k}. {v}" for k, v in choices.items()])
        prompt += "\n\nAnswer: "
        return prompt

    def evaluate_subject(self, jsonl_path: str, batch_size: int = 32) -> Dict:
        """Evaluate a single data file"""
        # Load data
        data = []
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))

        results = {'correct': 0, 'total': 0, 'predictions': []}
        
        # Batch processing evaluation
        for i in tqdm(range(0, len(data), batch_size)):
            batch_data = data[i:i+batch_size]
            prompts = []
            batch_info = []
            
            for item in batch_data:
                passage, question, choices, correct = self.process_jsonl_row(item)
                prompt = self.create_prompt(passage, question, choices)
                prompts.append(prompt)
                batch_info.append((question, correct))
            
            outputs = self.model.generate(prompts, self.sampling_params)
            
            for j, output in enumerate(outputs):
                try:
                    pred = output.outputs[0].text.strip()[0].upper()
                    if pred not in ['A', 'B', 'C', 'D', 'E']:
                        pred = 'INVALID'
                except:
                    pred = 'INVALID'
                
                question, correct = batch_info[j]
                is_correct = (pred == correct)
                results['correct'] += int(is_correct)
                results['total'] += 1
                results['predictions'].append({
                    'question': question,
                    'prediction': pred,
                    'target': correct,
                    'correct': is_correct
                })
        
        results['accuracy'] = results['correct'] / results['total']
        return results

    def evaluate_all_subjects(self, model: LLM, data_dir: str, batch_size: int = 32) -> Tuple[Dict, float]:
        all_results = {}
        
        # Get all jsonl files
        jsonl_files = sorted([f for f in os.listdir(data_dir) if f.endswith('.jsonl')])
        if not jsonl_files:
            raise FileNotFoundError(f"No JSONL files found in {data_dir}")
        
        print(f"Found {len(jsonl_files)} files to evaluate")
        
        # Show overall progress with tqdm
        for jsonl_file in tqdm(jsonl_files, desc="Evaluation progress"):
            subject_name = os.path.splitext(jsonl_file)[0]
            jsonl_path = os.path.join(data_dir, jsonl_file)
            
            try:
                results = self.evaluate_subject(jsonl_path, batch_size)
                all_results[subject_name] = results
                
                # Print current subject results
                print(f"{subject_name}: Accuracy = {results['accuracy']:.2%} ({results['correct']}/{results['total']})")
                
            except Exception as e:
                print(f"Error processing {jsonl_file}: {str(e)}")
                continue
        
        if not all_results:
            print("Warning: No files were successfully evaluated")
            return {}, 0.0
        
        # Calculate overall statistics
        total_correct = sum(res['correct'] for res in all_results.values())
        total_questions = sum(res['total'] for res in all_results.values())
        overall_accuracy = total_correct / total_questions if total_questions > 0 else 0.0
        
        # Print overall results
        print(f"\nOverall evaluation results:")
        print(f"Total questions: {total_questions}")
        print(f"Correct answers: {total_correct}")
        print(f"Overall accuracy: {overall_accuracy:.2%}")
        
        return all_results, overall_accuracy
    
class MMLU_ppl_Evaluator:
    def __init__(self, model):
        print(f"Loading PPL evaluator...")
        self.model = model
        # PPL evaluation needs to get prompt logprobs, set sampling parameters (deterministic generation)
        self.sampling_params = SamplingParams(
            temperature=0.0,  # Deterministic generation
            max_tokens=1,     # Only need to generate 1 token for logprob calculation
            prompt_logprobs=0  # Get logprob of the last token in prompt
        )
        
    def process_csv_row(self, row: pd.Series) -> Tuple[str, Dict[str, str]]:
        question = row[0]
        choices = {
            'A': row[1], 'B': row[2], 'C': row[3], 'D': row[4]
        }
        return question, choices  # No need for correct answer, PPL doesn't depend on labels
        
    def create_prompt(self, subject_name: str, question: str, choices: Dict[str, str]) -> str:
        # Maintain the same prompt construction as original code
        prompt = f'There is a single choice question about {subject_name.replace("_val", " ").replace("_", " ")}. Answer the question by replying A, B, C or D.'
        prompt += f"Question: {question}\n"
        prompt += f"A. {choices['A']}\nB. {choices['B']}\nC. {choices['C']}\nD. {choices['D']}\n"
        prompt += "Answer: "
        return prompt
    
    def evaluate_subject(self, subject_name: str, csv_path: str, batch_size: int = 16) -> Dict:
        df = pd.read_csv(csv_path, header=None)
        all_logprobs = []  # Store all valid logprobs
        
        for i in tqdm(range(0, len(df), batch_size), desc=f"Evaluating {subject_name} PPL"):
            batch_df = df.iloc[i:i+batch_size]
            prompts = []
            for _, row in batch_df.iterrows():
                question, choices = self.process_csv_row(row)  # Only get question and choices
                prompt = self.create_prompt(subject_name, question, choices)
                prompts.append(prompt)
            
            # Generate outputs and get logprobs
            outputs = self.model.generate(prompts, self.sampling_params)
            
            for output in outputs:
                # Extract prompt logprobs (logprob of last token)
                if not hasattr(output, 'prompt_logprobs') or output.prompt_logprobs is None:
                    continue
                
                # Get logprob at last position (prediction position after "Answer: ")
                last_logprob_dict = output.prompt_logprobs[-1] if output.prompt_logprobs else None
                if last_logprob_dict:
                    try:
                        # Get logprob at this position (take logprob of first possible token)
                        logprob = next(iter(last_logprob_dict.values())).logprob
                        if logprob is not None and logprob != float('-inf'):  # Filter invalid values
                            all_logprobs.append(logprob)
                    except (StopIteration, AttributeError):
                        continue  # Skip error cases
            
            # Clean up memory
            del outputs
            gc.collect()
            torch.cuda.empty_cache()
        
        # Calculate PPL: PPL = exp(-average logprob)
        if not all_logprobs:
            ppl = float('inf')  # PPL is infinite when no valid logprobs
        else:
            avg_logprob = np.mean(all_logprobs)
            ppl = np.exp(-avg_logprob)
        
        return {
            'ppl': ppl,
            'logprob_count': len(all_logprobs),  # Number of valid logprobs
            'subject': subject_name
        }


    def evaluate_all_subjects(self, model, data_dir: str, batch_size: int = 16) -> Tuple[Dict, float]:
        all_results = {}
        
        csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
        
        for csv_file in csv_files:
            subject_name = os.path.splitext(csv_file)[0]
            csv_path = os.path.join(data_dir, csv_file)
            results = self.evaluate_subject(subject_name, csv_path, batch_size)
            all_results[subject_name] = results
            print(f"{subject_name} PPL: {results['ppl']:.2f}")
        
        # Calculate average PPL across all subjects
        valid_ppls = [res['ppl'] for res in all_results.values() if res['ppl'] != float('inf')]
        overall_ppl = np.mean(valid_ppls) if valid_ppls else float('inf')
        
        return all_results, overall_ppl




class AGIEval_ppl_Evaluator:
    def __init__(self, model):
        print(f"Loading PPL evaluator...")
        self.model = model
        self.sampling_params = SamplingParams(
            temperature=0.0,  
            max_tokens=1,     
            prompt_logprobs=0  
        )
        
    def process_jsonl_row(self, item: dict) -> Tuple[str, Dict[str, str]]:
        passage = item.get('passage', '')
        question = item['question']
        raw_opts = item.get('options', [])
        choices = {}
        for opt in raw_opts:
            if isinstance(opt, str) and len(opt) > 2 and (opt[1] == '.' or opt[1] == ')'):
                key = opt[0].upper()
                choices[key] = opt[2:].strip()
            else:
                # Fall back to index mapping A,B,C...
                pass
        # If parsing fails, try to build by index
        if not choices and isinstance(raw_opts, list):
            letters = ['A', 'B', 'C', 'D', 'E']
            for idx, opt in enumerate(raw_opts):
                if idx < len(letters):
                    choices[letters[idx]] = opt

        return passage, question, choices  
        
    def create_prompt(self, passage: str, question: str, choices: Dict[str, str]) -> str:
        if passage:
            prompt = f"Please read the following passage and answer the question.\n\nPassage:\n{passage}\n\n"
        else:
            prompt = "Please answer the following question.\n\n"
        prompt += f"Question: {question}\n\n"
        if choices:
            prompt += "Options:\n"
            prompt += "\n".join([f"{k}. {v}" for k, v in choices.items()])
            prompt += "\n\n"
        prompt += "Answer: "
        return prompt
    
    def evaluate_subject(self, jsonl_path: str, batch_size: int = 16, gen_batch_size: int = 8) -> Dict:
        # Read jsonl data
        data = []
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
        all_logprobs = []
        for i in tqdm(range(0, len(data), batch_size), desc=f"Evaluating {os.path.basename(jsonl_path)} PPL"):
            batch = data[i:i+batch_size]
            prompts = []
            for item in batch:
                passage, question, choices = self.process_jsonl_row(item)
                prompt = self.create_prompt(passage, question, choices)
                prompts.append(prompt)

            # Split prompts into smaller generation sub-batches, process immediately after generation and release
            for j in range(0, len(prompts), gen_batch_size):
                sub_prompts = prompts[j:j+gen_batch_size]
                outputs = self.model.generate(sub_prompts, self.sampling_params)
                for output in outputs:
                    # Extract prompt_logprobs (logprob of last token)
                    if not hasattr(output, 'prompt_logprobs') or output.prompt_logprobs is None:
                        continue
                    last_logprob_dict = output.prompt_logprobs[-1] if output.prompt_logprobs else None
                    if last_logprob_dict:
                        try:
                            logprob = next(iter(last_logprob_dict.values())).logprob
                            if logprob is not None and logprob != float('-inf'):
                                all_logprobs.append(logprob)
                        except (StopIteration, AttributeError):
                            continue
                # Release and clean up VRAM in time
                del outputs
                gc.collect()
                torch.cuda.empty_cache()

            # Release prompts list
            del prompts
            gc.collect()
            torch.cuda.empty_cache()

        if not all_logprobs:
            ppl = float('inf')
        else:
            avg_logprob = np.mean(all_logprobs)
            ppl = np.exp(-avg_logprob)
        return {
            'ppl': ppl,
            'logprob_count': len(all_logprobs),
            'file': os.path.basename(jsonl_path)
        }