import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import time

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


class TRTFaceNetInference:
    def __init__(self, engine_path):
        print("[TRT] Loading engine...")

        # Only load engine here (NO CUDA CONTEXT HERE)
        with open(engine_path, "rb") as f:
            engine_data = f.read()

        runtime = trt.Runtime(TRT_LOGGER)
        self.engine = runtime.deserialize_cuda_engine(engine_data)

        if self.engine is None:
            raise RuntimeError("Failed to load engine")

        self.context = self.engine.create_execution_context()

        print("[TRT] Engine loaded successfully")

    def get_inference_time_ms(self, input_array):
        # 🔥 CREATE CUDA CONTEXT PER CALL (THIS FIXES FLASK ISSUE)
        cuda.init()
        device = cuda.Device(0)
        ctx = device.make_context()

        try:
            start = time.time()

            input_array = np.array(input_array, dtype=np.float32, order='C')

            d_input = cuda.mem_alloc(input_array.nbytes)
            d_output = cuda.mem_alloc(128 * 4)

            cuda.memcpy_htod(d_input, input_array)

            self.context.execute_v2([int(d_input), int(d_output)])

            output = np.empty((1, 128), dtype=np.float32)
            cuda.memcpy_dtoh(output, d_output)

            end = time.time()

            return output, (end - start) * 1000

        finally:
            ctx.pop()   # 🔥 VERY IMPORTANT