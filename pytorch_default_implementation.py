import torch
import torch.nn.functional as F

H, W, K = 256, 256, 3
device = "cuda"
dtype = torch.float32

input_tensor = torch.ones((1, 1, H, W), device=device, dtype=dtype)
kernel = torch.ones((1, 1, K, K), device=device, dtype=dtype)

start_event = torch.cuda.Event(enable_timing=True)
end_event = torch.cuda.Event(enable_timing=True)

num_iters = 100
start_event.record()
for _ in range(num_iters):
    out = F.conv2d(input_tensor, kernel, padding=K//2)
end_event.record()

# Wait for GPU to finish
torch.cuda.synchronize()

total_ms = start_event.elapsed_time(end_event)
avg_ms = total_ms / num_iters
print(f"Average PyTorch conv2d time: {avg_ms:.6f} ms per call")

print("Output sample (center 5x5):")
print(out[0, 0, H//2-2:H//2+3, W//2-2:W//2+3].cpu().numpy())
