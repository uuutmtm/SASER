import struct


def float16_to_binary16(f):
    f_bytes = struct.pack('!e', f)
    f_int = struct.unpack('!H', f_bytes)[0]
    binary_str = f'{f_int:016b}'
    return binary_str




