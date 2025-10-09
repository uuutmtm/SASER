import torch
from vllm import LLM
from torch.nested import nested_tensor
from ..embed import embed, is_nested_tensor
from ...evaluator import MMLU_acc_Evaluator


if __name__ == "__main__":
    model_path = '/home/SASER/model/llama-2-7b-chat.Q8_0.gguf'
    model = LLM(model=model_path, tensor_parallel_size=torch.cuda.device_count(), enforce_eager=True, trust_remote_code=True, gpu_memory_utilization=0.7)

    # Get all parameters of the model
    engine_model = model.llm_engine.model_executor.driver_worker.model_runner.model.model
    all_parameters = list(engine_model.named_parameters())
    total_params = len(all_parameters)
    print(f"Total number of model parameters: {total_params}")

    for round in range(1):
        accuracys_all = []
        
        # Perform embedding operation on all parameters of the entire model
        print(f"\nStarting embedding operation on all parameters of the entire model")

        for n in [1,2,3,4]:  # Number of embedding bits
            # Backup data of all parameters
            param_backups = {}
            for name, param in all_parameters:
                param_backups[name] = param.data.clone()

            # Perform embedding operation on all parameters
            for name, param in all_parameters:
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
                            print(f"Failed to reconstruct NestedTensor for parameter {name}: {e}")
                            raise e
                    else:
                        embeded_param = embed(param.data, n)
                    param.data.copy_(embeded_param)
                except Exception as e:
                    print(f"Failed to embed parameter {name}: {e}")

            # Evaluate model performance after embedding all parameters
            DATA_DIR = "../datasets/mmlu/val"
            results, accuracy = MMLU_acc_Evaluator.evaluate_all_subjects(model, DATA_DIR)
            accuracys_all.append({ 'n_bits': n, 'accuracy': accuracy })
            print(f"Accuracy of embedding {n} bits in all parameters of the entire model: {accuracy:.2%}")

            # Restore all parameters
            for name, param in all_parameters:
                param.data.copy_(param_backups[name])

            # Record results
            with open('../outputs/acc_llama_q8_model.txt', 'a', encoding='utf-8') as f:
                f.write(f"Accuracy of embedding {n} bits in all parameters of the entire model: {accuracy:.2%}\n")


    print("Experiment on all parameters of the entire model completed")