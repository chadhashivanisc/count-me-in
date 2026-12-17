import torch

print("PyTorch version:", torch.__version__)
print("GPU available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU name:", torch.cuda.get_device_name(0))
    memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"GPU memory: {memory_gb:.1f} GB")

    # A tiny real test: do a calculation on the GPU
    x = torch.rand(1000, 1000, device="cuda")
    y = x @ x
    print("GPU test calculation worked:", y.shape)