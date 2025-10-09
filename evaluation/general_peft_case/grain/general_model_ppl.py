import torch
from vllm import LLM
import copy
import gc
from ..embed import embed_llama
from ...evaluator import MMLU_ppl_Evaluator


if __name__ == "__main__":
    model_path = '/home/SASER/model/Llama-2-7b-chat-hf'
    DATA_DIR = "../datasets/mmlu/val"
    batch_size = 16  # Can be adjusted according to GPU memory
    
    # Load model (using vllm)
    model = LLM(
        model=model_path,
        tensor_parallel_size=torch.cuda.device_count(),
        enforce_eager=True,
        trust_remote_code=True,
        gpu_memory_utilization=0.9  # Increase memory utilization
    )

    # Get all parameters of the model
    engine_model = model.llm_engine.model_executor.driver_worker.model_runner.model.model
    all_parameters = list(engine_model.named_parameters())
    total_params = len(all_parameters)
    print(f"Total number of model parameters: {total_params}")

    for round in range(1):
        # Start embedding operation for all parameters of the entire model
        print(f"\nStarting embedding operation for all parameters of the entire model")


        for n in [1,2,3,4]:  # Number of embedding bits
            # Backup data of all parameters
            param_backups = {}
            for name, param in all_parameters:
                param_backups[name] = param.data.clone()

            for name, param in all_parameters:
                embed_llama(param.data, n)
                
                # Evaluate model PPL after embedding
                subject_results, overall_ppl = MMLU_ppl_Evaluator.evaluate_all_subjects(model, DATA_DIR, batch_size)
                print(f"Average PPL after {n}-bit embedding for all parameters of the entire model: {overall_ppl:.2f}")
                
                # Restore all parameters
            for name, param in all_parameters:
                param.data.copy_(param_backups[name])

                # Record results
                with open('../outputs/llama_model_ppl_mmlu', 'a', encoding='utf-8') as f:
                    f.write(f"Average PPL after {n}-bit embedding for all parameters of the entire model: {overall_ppl:.2f}\n")
                
                # Clean up memory
                gc.collect()
                torch.cuda.empty_cache()


    print("Experiment on all parameters of the entire model completed")