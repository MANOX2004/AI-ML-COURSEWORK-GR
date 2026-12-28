import torch
import time
from model_loader import load_model

model = load_model()

sample = torch.randn(1, 1, 48, 48)

times = []

with torch.inference_mode():

    # Warm-up
    for i in range(10):
        model(sample)

    # Performance test
    for i in range(100):

        start = time.perf_counter()

        model(sample)

        end = time.perf_counter()

        times.append((end - start) * 1000)

average_time = sum(times) / len(times)

print("Performance test completed")
print("Total predictions:", len(times))
print(f"Average inference time: {average_time:.2f} ms")
print(f"Minimum inference time: {min(times):.2f} ms")
print(f"Maximum inference time: {max(times):.2f} ms")
print(f"Model throughput: {1000 / average_time:.2f} predictions/sec")