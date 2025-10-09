import torch
from vllm import LLM
import copy
import gc
from .embed import embed_glm
from ..evaluator import AGIEval_ppl_Evaluator


if __name__ == "__main__":
    model_path = '/home/SASER/model/chatglm3-6b/ZhipuAI/chatglm3-6b'
    DATA_DIR = "../datasets/AGIEval/data/v1"
    batch_size = 8  # Can be adjusted according to GPU memory
    
    # Load model (using vllm)
    model = LLM(
        model=model_path,
        tensor_parallel_size=torch.cuda.device_count(),
        enforce_eager=True,
        trust_remote_code=True,
        gpu_memory_utilization=0.6  # Increase memory utilization
    )

    # Get all layers of the model
    engine_model = model.llm_engine.model_executor.driver_worker.model_runner.model
    total_layers = len(engine_model.transformer.encoder.layers)  # Correct layer access path
    print(f"Total number of model layers: {total_layers}")

    for round in range(1):
        ppl_results_all = []  # Store PPL results for all layers
        
        # Process layer by layer
        for layer_idx in range(total_layers):
            ppl_layer = []  # Store PPL results for current layer with different embedding bits
            for n in [9,10,11,12,13]:  # Number of embedding bits
                print(f"\nProcessing layer {layer_idx}, embedding {n} bits of information")
                
                # Get current layer and backup parameters
                current_layer = engine_model.transformer.encoder.layers[layer_idx]
                param_backups = {name: copy.deepcopy(param.data) for name, param in current_layer.named_parameters()}
                
                # Embed information into all parameters of current layer
                for name, param in current_layer.named_parameters():
                    try:
                        embeded_param = embed_glm(param.data, n)
                        param.data.copy_(embeded_param)
                        del embeded_param
                        gc.collect()
                        torch.cuda.empty_cache()
                    except Exception as e:
                        print(f"Failed to embed parameter {name}: {e}")
                
                # Evaluate model PPL after embedding
                subject_results, overall_ppl = AGIEval_ppl_Evaluator.evaluate_all_subjects(model, DATA_DIR, batch_size)
                ppl_layer.append(overall_ppl)
                print(f"Average PPL after embedding {n} bits in layer {layer_idx}: {overall_ppl:.2f}")
                
                # Record results
                with open('../outputs/glm_ppl_agieval.txt', 'a', encoding='utf-8') as f:
                    f.write(f"Average PPL of embedding {n} bits in layer {layer_idx}: {overall_ppl:.2f}\n")
                
                # Restore original parameters
                for name, param in current_layer.named_parameters():
                    param.data.copy_(param_backups[name])
                
                # Clean up memory
                gc.collect()
                torch.cuda.empty_cache()

            ppl_results_all.append(ppl_layer)

    print("All layer experiments completed")