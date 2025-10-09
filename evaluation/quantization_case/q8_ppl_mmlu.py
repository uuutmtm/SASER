import torch
from vllm import LLM
from torch.nested import nested_tensor
from .embed import embed, is_nested_tensor
from ..evaluator import MMLU_ppl_Evaluator


if __name__ == "__main__":
    model_path = '../model/llama-2-7b-chat.Q8_0.gguf'
    model = LLM(model=model_path, tensor_parallel_size=torch.cuda.device_count(), enforce_eager=True, trust_remote_code=True, gpu_memory_utilization=0.7)

    # Get all layers of the model
    engine_model = model.llm_engine.model_executor.driver_worker.model_runner.model.model
    total_layers = len(engine_model.layers)
    print(f"Total number of model layers: {total_layers}")

    for round in range(1):
        ppl_results_all = []
        
        # Iterate through all layers, processing one layer at a time
        for layer_idx in range(total_layers):
            ppl_layer = []
            for n in [4]:
                # Get all parameters of the current layer
                current_layer = engine_model.layers[layer_idx]
                param_names = [name for name, _ in current_layer.named_parameters()]
                print(f"\nProcessing layer {layer_idx}, containing parameters: {param_names}")

                # Backup all parameters of the current layer
                param_backups = {}
                for name, param in current_layer.named_parameters():
                    param_backups[name] = param.data.clone()

                # Perform embedding operation on all parameters of the current layer
                for name, param in current_layer.named_parameters():
                    try:
                        # Embed n bits of information and replace original parameters; pass parameter name to handle AWQ format correctly
                        if is_nested_tensor(param.data):
                            sub_tensors = list(param.data.unbind())
                            processed_subs = [embed(sub, n, name) for sub in sub_tensors] 
                            try:
                                # Get device and dtype from sub-tensors (avoid hardcoding to ensure consistency)
                                device = processed_subs[0].device if processed_subs else param.device
                                dtype = processed_subs[0].dtype if processed_subs else param.dtype
                                
                                # Call official function to construct NestedTensor (default layout is strided, consistent with original data)
                                reconstructed_nt = nested_tensor(
                                    tensor_list=processed_subs,  # List of processed sub-tensors
                                    device=device,               # Keep the same device as sub-tensors (e.g., cuda:0)
                                    dtype=dtype,                 # Keep data type (e.g., torch.uint8)
                                    requires_grad=param.requires_grad  # Inherit whether gradients are required from original
                                )
                                
                                print(f"Successfully reconstructed processed_subs into NestedTensor, device: {device}, dtype: {dtype}")
                                embeded_param = reconstructed_nt
                            
                            except Exception as e:
                                print(f"Failed to reconstruct NestedTensor: {e}")
                                # Return list of sub-tensors if reconstruction fails (or handle as needed)
                                raise e
                        else: 
                            embeded_param = embed(param.data, n)
                        # Copy only if shapes match
                        # if embeded_param.shape != param.data.shape:
                        #     print(f"Warning: Shape mismatch for parameter {name} before and after embedding, skipping this parameter")
                        #     continue
                        param.data.copy_(embeded_param)
                    except Exception as e:
                        print(f"Failed to embed parameter {name}: {e}")

                # Evaluate model performance after embedding current layer
                DATA_DIR = "../datasets/mmlu/val"
                batch_size = 16
                # Evaluate model PPL after embedding
                subject_results, overall_ppl = MMLU_ppl_Evaluator.evaluate_all_subjects(model, DATA_DIR, batch_size)
                ppl_layer.append(overall_ppl)
                print(f"Average PPL after embedding {n} bits in layer {layer_idx}: {overall_ppl:.2f}")

                # Restore all parameters of the current layer
                for name, param in current_layer.named_parameters():
                    if name in param_backups:
                        param.data.copy_(param_backups[name])

                # Record results
                with open('../outputs/ppl_llama_q8.txt', 'a', encoding='utf-8') as f:
                    f.write(f"Average PPL of embedding {n} bits in layer {layer_idx}: {overall_ppl:.2f}\n")

            ppl_results_all.append(ppl_layer)
            
    print("All layer experiments completed")