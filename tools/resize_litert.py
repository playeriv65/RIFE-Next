"""Sets the size of the frames in a LiteRT file for any size, before it is loaded: python tools/resize_litert.py rife-any-all-3.tflite 853x480 out.tflite

Behind the end of such a file stand rows of four numbers and then how many rows there are. A row says where in the file a number lies that depends
on the size, and what it has to be: one of the sizes below, shifted right, plus a number."""

import struct
import sys
from pathlib import Path


def network_size(n):
    """Width or height of the picture that the network sees"""
    return (n + 127) // 128 * 128


def resized(file, width, height):
    file = bytearray(file)
    sizes = width, height, network_size(width), network_size(height)
    (count,) = struct.unpack_from('<i', file, len(file) - 4)
    for at, of, shift, more in struct.iter_unpack('<4i', file[len(file) - 4 - 16 * count : -4]):
        struct.pack_into('<i', file, at, (sizes[of] >> shift) + more)
    return bytes(file)


if __name__ == '__main__':
    source, size, out = sys.argv[1:]
    Path(out).write_bytes(resized(Path(source).read_bytes(), *map(int, size.split('x'))))
