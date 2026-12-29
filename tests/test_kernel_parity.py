import ctypes
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]


def main():
    library = ctypes.CDLL(str(ROOT / 'kernels' / 'ternary_avx2.dll'))
    for name in ('ternary_gemm_i2_scalar', 'ternary_gemm_i2_avx2'):
        function = getattr(library, name)
        function.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                             ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        function.restype = None
    random.seed(42)
    for k in (128, 256):
        m, n = 3, 5
        weights = (ctypes.c_uint8 * (n * (k // 4)))(*[random.randrange(256) for _ in range(n * (k // 4))])
        activations = (ctypes.c_int8 * (m * k))(*[random.randrange(-5, 6) for _ in range(m * k)])
        scalar_output = (ctypes.c_int32 * (m * n))()
        avx_output = (ctypes.c_int32 * (m * n))()
        library.ternary_gemm_i2_scalar(weights, activations, scalar_output, m, n, k)
        library.ternary_gemm_i2_avx2(weights, activations, avx_output, m, n, k)
        assert list(scalar_output) == list(avx_output), (k, list(scalar_output), list(avx_output))
    print({'status': 'ok', 'scalar_avx2_parity': True, 'dimensions': [(3, 5, 128), (3, 5, 256)]})


if __name__ == '__main__':
    main()
