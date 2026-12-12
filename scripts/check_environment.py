import torch

print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

assert torch.cuda.is_available()

print("GPU:", torch.cuda.get_device_name(0))
print("Compute capability:", torch.cuda.get_device_capability())
print("Supported architectures:", torch.cuda.get_arch_list())

x = torch.randn(1024, 1024, device="cuda", requires_grad=True)
w = torch.randn(1024, 1024, device="cuda", requires_grad=True)

y = x @ w
loss = y.square().mean()
loss.backward()

torch.cuda.synchronize()

print("Forward pass: OK")
print("Backward pass: OK")
