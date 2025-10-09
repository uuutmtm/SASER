import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2,0"
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import torch
from vllm import LLM, SamplingParams

import sys
import argparse
import struct
import hashlib
import struct
from pathlib import Path
import random


import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
from tqdm import tqdm
import time
import copy

def embed_llama(tensor, n):
    float16_flag = False
    if tensor.dtype == torch.float16:
        float_dtype = torch.float16
        uint_dtype = torch.uint16
        float16_flag = True
    elif tensor.dtype == torch.int8:
        uint_dtype = torch.uint8
    else:
        raise ValueError("Only support float16 and int8")
        
    shape = tensor.shape
    if float16_flag:
        tensor_reshape = tensor.view(-1)
        tensor_np = tensor_reshape.cpu().numpy()
        tensor_uint = struct.unpack(f'{tensor_np.size}H', struct.pack(f'{tensor_np.size}e', *tensor_np))
    else:
        tensor_uint = tensor.cpu().numpy()
    
    current_time = int(time.time())
    torch.manual_seed(current_time)

    zero_bits = torch.randint(0, 2 ** n, shape, dtype=uint_dtype, device=tensor.device)
    mask = (1 << n) - 1
    
    if float16_flag:
        tensor_uint_np = torch.tensor(tensor_uint, dtype=uint_dtype).reshape(shape=shape).numpy()
    else:
        tensor_uint_np = tensor_uint
    
    zero_mask = zero_bits.cpu().numpy()
    tensor_uint = (tensor_uint_np & ~mask) | (zero_mask & mask)
    
    if float16_flag:
        tensor_new_int = torch.tensor(tensor_uint, dtype=torch.uint16, device=tensor.device)
        tensor_new_np = tensor_new_int.view(-1).cpu().numpy()
        tensor_float16_np = struct.unpack(f'{tensor_new_np.size}e', struct.pack(f'{tensor_new_np.size}H', *tensor_new_np))
        tensor_new = torch.tensor(tensor_float16_np, dtype=float_dtype, device=tensor.device).reshape(shape=shape)
    else:
        tensor_new = torch.tensor(tensor_uint, dtype=torch.int8, device=tensor.device)
        
    return tensor_new


def embed_glm(tensor, n):
    float16_flag = False
    if tensor.dtype == torch.float16:
        float_dtype = torch.float16
        uint_dtype = torch.uint16
        float16_flag = True
    elif tensor.dtype == torch.int8:
        uint_dtype = torch.uint8
    else:
        raise ValueError("Only support float16 and int8")
        
    shape = tensor.shape
    if float16_flag:
        tensor_reshape = tensor.view(-1)
        tensor_np = tensor_reshape.cpu().numpy()
        tensor_uint = struct.unpack(f'{tensor_np.size}H', struct.pack(f'{tensor_np.size}e', *tensor_np))
    else:
        tensor_uint = tensor.cpu().numpy()
    
    current_time = int(time.time())
    torch.manual_seed(current_time)

    zero_bits = torch.randint(0, 2 ** n, shape, dtype=uint_dtype, device=tensor.device)
    mask = (1 << n) - 1
    
    if float16_flag:
        tensor_uint_np = torch.tensor(tensor_uint, dtype=uint_dtype).reshape(shape=shape).numpy()
    else:
        tensor_uint_np = tensor_uint
    
    zero_mask = zero_bits.cpu().numpy()
    tensor_uint = (tensor_uint_np & ~mask) | (zero_mask & mask)
    
    if float16_flag:
        tensor_new_int = torch.tensor(tensor_uint, dtype=torch.uint16, device=tensor.device)
        tensor_new_np = tensor_new_int.view(-1).cpu().numpy()
        tensor_float16_np = struct.unpack(f'{tensor_new_np.size}e', struct.pack(f'{tensor_new_np.size}H', *tensor_new_np))
        tensor_new = torch.tensor(tensor_float16_np, dtype=float_dtype, device=tensor.device).reshape(shape=shape)
    else:
        tensor_new = torch.tensor(tensor_uint, dtype=torch.int8, device=tensor.device)
        
    return tensor_new


