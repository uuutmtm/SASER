import torch
import struct
import numpy as np
import time


def embed(tensor, n, is_4bit=False):
    if is_4bit:
        if n < 1 or n > 4:
            raise ValueError("For 4-bit quantization, n must be between 1 and 4")
    
    float16_flag = False
    uint_dtype = None
    
    # Determine tensor type and corresponding unsigned type
    if tensor.dtype == torch.float16:
        float_dtype = torch.float16
        uint_dtype = torch.uint16
        float16_flag = True
    elif tensor.dtype == torch.int8 or tensor.dtype == torch.uint8:
        uint_dtype = torch.uint8
    elif tensor.dtype == torch.int32:
        uint_dtype = torch.uint32  # For int32 type processing
    else:
        raise ValueError(f"Unsupported tensor type: {tensor.dtype}, only float16, int8, and int32 are supported")
        
    shape = tensor.shape
    
    # Convert tensor to numpy array for bit manipulation
    if float16_flag:
        tensor_reshape = tensor.view(-1)
        tensor_np = tensor_reshape.cpu().numpy()
        tensor_uint = struct.unpack(f'{tensor_np.size}H', struct.pack(f'{tensor_np.size}e', *tensor_np))
    else:
        # Process int8, int32, or 4-bit types
        tensor_uint = tensor.cpu().numpy()
    
    # Generate random seed and random bits to embed
    current_time = int(time.time())
    torch.manual_seed(current_time)
    zero_bits = torch.randint(0, 2 ** n, shape, dtype=uint_dtype, device=tensor.device)
    
    if is_4bit and tensor.dtype == torch.int32:
        # 4-bit quantization stored as int32: each int32 contains 8 4-bit values
        mask = (1 << n) - 1  # Mask to extract the lower n bits
        zero_mask = zero_bits.cpu().numpy()
        
        # Array to store processed results
        processed = np.empty_like(tensor_uint)
        
        # Iterate through each element, processing 8 4-bit units
        for i in np.ndindex(tensor_uint.shape):
            value = tensor_uint[i]
            rand_val = zero_mask[i]
            
            # Process each 4-bit unit
            for shift in range(0, 32, 4):  # 0, 4, 8, ..., 28 (8 units total)
                # Extract current 4-bit unit
                nibble = (value >> shift) & 0x0F
                
                # Embed n bits of information
                nibble = (nibble & ~mask) | (rand_val & mask)
                
                # Put processed 4-bit unit back in place
                value = (value & ~(0x0F << shift)) | (nibble << shift)
            
            processed[i] = value
        
        tensor_uint = processed
        
    elif is_4bit and tensor.dtype == torch.int8:
        # 4-bit quantization stored as int8: each int8 contains 2 4-bit values
        mask = (1 << n) - 1  # Mask to extract the lower n bits
        
        # Process lower 4 bits
        lower_nibble = tensor_uint & 0x0F  # Extract lower 4 bits
        lower_nibble = (lower_nibble & ~mask) | (zero_bits.cpu().numpy() & mask)  # Embed information
        
        # Process upper 4 bits (starting from 5th bit from the end)
        upper_nibble = (tensor_uint & 0xF0) >> 4  # Extract upper 4 bits
        upper_nibble = (upper_nibble & ~mask) | (zero_bits.cpu().numpy() & mask)  # Embed information
        
        # Recombine lower and upper 4 bits
        tensor_uint = lower_nibble | (upper_nibble << 4)
        
    else:
        # Original int8 or float16 processing
        mask = (1 << n) - 1
        if float16_flag:
            tensor_uint_np = torch.tensor(tensor_uint, dtype=uint_dtype).reshape(shape=shape).numpy()
        else:
            tensor_uint_np = tensor_uint
        
        zero_mask = zero_bits.cpu().numpy()
        tensor_uint = (tensor_uint_np & ~mask) | (zero_mask & mask)
    
    # Convert back to original tensor type
    if float16_flag:
        tensor_new_int = torch.tensor(tensor_uint, dtype=torch.uint16, device=tensor.device)
        tensor_new_np = tensor_new_int.view(-1).cpu().numpy()
        tensor_float16_np = struct.unpack(f'{tensor_new_np.size}e', struct.pack(f'{tensor_new_np.size}H', *tensor_new_np))
        tensor_new = torch.tensor(tensor_float16_np, dtype=float_dtype, device=tensor.device).reshape(shape=shape)
    else:
        # Convert back to int8 or int32 based on original type
        if tensor.dtype == torch.int8:
            target_dtype = torch.int8
        elif tensor.dtype == torch.uint8:
            target_dtype = torch.uint8
        else:
            target_dtype = torch.int32
        tensor_new = torch.tensor(tensor_uint, dtype=target_dtype, device=tensor.device)
        
    return tensor_new

def is_nested_tensor(tensor):
    """Check if the tensor is of NestedTensor type"""
    return hasattr(tensor, 'is_nested') and tensor.is_nested