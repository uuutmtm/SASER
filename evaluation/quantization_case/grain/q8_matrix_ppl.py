import torch
from vllm import LLM
from torch.nested import nested_tensor
from ..embed import embed, is_nested_tensor
from ...evaluator import MMLU_ppl_Evaluator


if __name__ == "__main__":
    model_path = '../model/llama-2-7b-chat.Q8_0.gguf'
    model = LLM(model=model_path, tensor_parallel_size=torch.cuda.device_count(), enforce_eager=True, trust_remote_code=True, gpu_memory_utilization=0.7)

    # Get all layers of the model
    engine_model = model.llm_engine.model_executor.driver_worker.model_runner.model.model
    total_layers = len(engine_model.layers)
    print(f"Total number of model layers: {total_layers}")

    for round in range(1):

        # Get parameter names of layer 0 and filter parameters containing "mlp"
        all_params = [name for name, _ in engine_model.layers[0].named_parameters()]
        # Keep only parameters whose names contain "mlp"
        mlp_params = [name for name in all_params if 'gate' in name.lower()]
        print(f"Will embed individually on all layers by parameter name, only processing parameters containing mlp: {mlp_params}")


        # Iterate through all layers, processing one layer at a time
        # Embed and evaluate each "mlp"-containing parameter name across all layers at once
        for param_name in mlp_params:
            accuracys_param = []
            print(f"\nProcessing parameter: {param_name} (across all layers)")


            for n in [4,5,6]:  # Number of embedding bits
                # Backup data of this parameter in all layers
                param_backups = {}
                for layer_idx in range(total_layers):
                    layer = engine_model.layers[layer_idx]
                    for name, param in layer.named_parameters():
                        if name == param_name:
                            param_backups[(layer_idx, name)] = param.data.clone()

                # Perform embedding operation on this parameter in all layers
                for layer_idx in range(total_layers):
                    layer = engine_model.layers[layer_idx]
                    for name, param in layer.named_parameters():
                        if name == param_name:
                            try:
                                # Check if it's a nested tensor
                                if is_nested_tensor(param.data):
                                    sub_tensors = list(param.data.unbind())
                                    processed_subs = [embed(sub, n) for sub in sub_tensors] 
                                    try:
                                        # Get device and dtype from sub-tensors
                                        device = processed_subs[0].device if processed_subs else param.device
                                        dtype = processed_subs[0].dtype if processed_subs else param.dtype
                                        
                                        # Reconstruct NestedTensor
                                        reconstructed_nt = nested_tensor(
                                            tensor_list=processed_subs,
                                            device=device,
                                            dtype=dtype,
                                            requires_grad=param.requires_grad
                                        )
                                        embeded_param = reconstructed_nt
                                    except Exception as e:
                                        print(f"Failed to reconstruct NestedTensor for parameter {name} in layer {layer_idx}: {e}")
                                        raise e
                                else:
                                    embeded_param = embed(param.data, n)
                                param.data.copy_(embeded_param)
                            except Exception as e:
                                print(f"Failed to embed parameter {name} in layer {layer_idx}: {e}")

                # Evaluate model performance after embedding current layer
                DATA_DIR = "../datasets/mmlu/val"
                batch_size = 16
                # Evaluate model PPL after embedding
                subject_results, overall_ppl = MMLU_ppl_Evaluator.evaluate_all_subjects(model, DATA_DIR, batch_size)
                print(f"Average PPL after embedding {n} bits in layer {layer_idx}: {overall_ppl:.2f}")

                # Restore this parameter in all layers
                for layer_idx in range(total_layers):
                    layer = engine_model.layers[layer_idx]
                    for name, param in layer.named_parameters():
                        if name == param_name:
                            param.data.copy_(param_backups[(layer_idx, name)])

                # Record results
                with open('../outputs/ppl_llama_q8_matrix.txt', 'a', encoding='utf-8') as f:
                    f.write(f"Average PPL of embedding {n} bits in layer {layer_idx}: {overall_ppl:.2f}\n")

            
    print("Experiment completed")