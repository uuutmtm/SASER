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

    # Get all layers of the model
    engine_model = model.llm_engine.model_executor.driver_worker.model_runner.model.model
    total_layers = len(engine_model.layers)
    print(f"Total number of model layers: {total_layers}")

    for round in range(1):

        # Get parameter names from layer 0, filter out parameters containing "mlp"
        all_params = [name for name, _ in engine_model.layers[0].named_parameters()]
        # Only keep parameters whose names contain "mlp"
        mlp_params = [name for name in all_params if 'gate' in name.lower()]
        print(f"Will embed by parameter name across all layers, only processing parameters containing mlp: {mlp_params}")

        # Embed and evaluate each parameter name across all layers at once
        for param_name in mlp_params:
            print(f"\nProcessing parameter: {param_name} (across all layers)")

            for n in [11,12]:  # Can be modified to list of embedding bits to test
                # Backup data of this parameter in all layers
                param_backups = {}
                for layer_idx in range(total_layers):
                    layer = engine_model.layers[layer_idx]
                    for name, param in layer.named_parameters():
                        if name == param_name:
                            param_backups[(layer_idx, name)] = copy.deepcopy(param.data)

                # Perform embedding operation on this parameter in all layers
                for layer_idx in range(total_layers):
                    layer = engine_model.layers[layer_idx]
                    for name, param in layer.named_parameters():
                        if name == param_name:
                            try:
                                embeded_param = embed_llama(param.data, n)
                                param.data.copy_(embeded_param)
                            except Exception as e:
                                print(f"Embedding failed for parameter {name} in layer {layer_idx}: {e}")
                
                # Evaluate model PPL after embedding
                subject_results, overall_ppl = MMLU_ppl_Evaluator.evaluate_all_subjects(model, DATA_DIR, batch_size)
                print(f"Average PPL after {n}-bit embedding of parameter {param_name} in all layers: {overall_ppl:.2f}")
                
                # Restore this parameter in all layers
                for layer_idx in range(total_layers):
                    layer = engine_model.layers[layer_idx]
                    for name, param in layer.named_parameters():
                        if name == param_name:
                            param.data.copy_(param_backups[(layer_idx, name)])

                # Record results
                with open('../outputs/llama_matrix_ppl_mmlu', 'a', encoding='utf-8') as f:
                    f.write(f"Average PPL after {n}-bit embedding of parameter {param_name} in all layers: {overall_ppl:.2f}\n")
                
                # Clean up memory
                gc.collect()
                torch.cuda.empty_cache()


    print("Experiment on this parameter type across all layers completed")