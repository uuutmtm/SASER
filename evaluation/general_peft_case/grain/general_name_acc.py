import torch
from vllm import LLM
import copy
from ..embed import embed_llama
from ...evaluator import MMLU_acc_Evaluator


if __name__ == "__main__":
    model_path = '/home/SASER/model/Llama-2-7b-chat-hf'
    model = LLM(model=model_path, tensor_parallel_size=torch.cuda.device_count(), enforce_eager=True, trust_remote_code=True)

    # Get all layers of the model (assuming model structure is engine_model.layers, adjust according to actual model)
    engine_model = model.llm_engine.model_executor.driver_worker.model_runner.model.model
    total_layers = len(engine_model.layers)  # Get total number of layers
    print(f"Total number of model layers: {total_layers}")

    for round in range(1):
        accuracys_all = []

        # Get parameter names from layer 0 as the list of parameter types to process individually across all layers
        param_bases = [name for name, _ in engine_model.layers[0].named_parameters()]
        print(f"Will embed by parameter name across all layers: {param_bases}")

        # Embed and evaluate each parameter name across all layers at once
        for param_name in param_bases:
            accuracys_param = []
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

                # Evaluate model performance after embedding this parameter in all layers
                DATA_DIR = "../datasets/mmlu/val"
                results, accuracy = MMLU_acc_Evaluator.evaluate_all_subjects(model, DATA_DIR)
                accuracys_param.append(accuracy)
                print(f"Accuracy of parameter {param_name} with {n}-bit embedding in all layers: {accuracy:.2%}")

                # Restore this parameter in all layers
                for layer_idx in range(total_layers):
                    layer = engine_model.layers[layer_idx]
                    for name, param in layer.named_parameters():
                        if name == param_name:
                            param.data.copy_(param_backups[(layer_idx, name)])

                # Record results
                with open('../outputs/llama_name_acc_mmlu.txt', 'a', encoding='utf-8') as f:  # Fixed typo in file path
                    f.write(f"Accuracy of parameter {param_name} with {n}-bit embedding in all layers: {accuracy:.2%}\n")

            accuracys_all.append({ 'param_name': param_name, 'accuracies': accuracys_param })

    print("Experiment on all parameter types across all layers completed")