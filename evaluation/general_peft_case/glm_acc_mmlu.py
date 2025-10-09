import torch
from vllm import LLM
import copy
from .embed import embed_glm
from ..evaluator import MMLU_acc_Evaluator




if __name__ == "__main__":
    model_path = '/home/SASER/model/chatglm3-6b/ZhipuAI/chatglm3-6b'
    model = LLM(model=model_path, tensor_parallel_size=torch.cuda.device_count(), enforce_eager=True, trust_remote_code=True)

    # Get all layers of the model (correct the layer access path for ChatGLM3)
    engine_model = model.llm_engine.model_executor.driver_worker.model_runner.model
    # The layer structure of ChatGLM3 is in transformer.encoder.layers
    total_layers = len(engine_model.transformer.encoder.layers)  # Correct the layer access path
    print(f"Total number of model layers: {total_layers}")

    for round in range(1):
        accuracys_all = []
        
        # Iterate through all layers, processing one layer at a time
        for layer_idx in range(total_layers):  # Modified to iterate through all layers
            accuracys_layer = []
            for n in [9,10,11,12,13]:  # Can be modified to the list of embedding bits to test
                # Get current layer (correct layer access path)
                current_layer = engine_model.transformer.encoder.layers[layer_idx]  # Correct layer access path
                param_names = [name for name, _ in current_layer.named_parameters()]
                print(f"\nProcessing layer {layer_idx}, containing parameters: {param_names}")

                # Backup all parameters of the current layer
                param_backups = {}
                for name, param in current_layer.named_parameters():
                    param_backups[name] = copy.deepcopy(param.data)  # Deep copy for backup

                # Perform embedding operation on all parameters of the current layer
                for name, param in current_layer.named_parameters():
                    try:
                        # Embed n bits of information and replace original parameters
                        embeded_param = embed_glm(param.data, n)
                        param.data.copy_(embeded_param)
                    except Exception as e:
                        print(f"Failed to embed parameter {name}: {e}")

                # Evaluate model performance after embedding current layer
                DATA_DIR = "../datasets/mmlu/val"
                results, accuracy = MMLU_acc_Evaluator.evaluate_all_subjects(model, DATA_DIR)
                accuracys_layer.append(accuracy)
                print(f"Accuracy of embedding {n} bits in layer {layer_idx}: {accuracy:.2%}")

                # Restore all parameters of the current layer (to avoid affecting experiments on the next layer)
                for name, param in current_layer.named_parameters():
                    param.data.copy_(param_backups[name])

                # Record results
                with open('../outputs/glm_acc_mmlu.txt', 'a', encoding='utf-8') as f:
                    f.write(f"Accuracy of embedding {n} bits in layer {layer_idx}: {accuracy:.2%}\n")

            accuracys_all.append(accuracys_layer)

    print("All layer experiments completed")