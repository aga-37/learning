# check_env.py —— PyTorch 环境自检

# 1. 先确认装没装
try:
    import torch
except ImportError:
    print("❌ 没装 PyTorch")
    print("   请运行: pip install torch -i https://mirrors.aliyun.com/pypi/simple/")
    raise SystemExit

print("=" * 45)
print(f"✅ PyTorch 版本：{torch.__version__}")

# 2. 基本张量运算
x = torch.tensor([1.0, 2.0, 3.0])
print(f"✅ 张量运算：{x} * 2 = {x * 2}")

# 3. 矩阵乘法（对应你 NumPy 学的 (m,k)@(k,n)）
A = torch.randn(3, 2)
B = torch.randn(2, 4)
print(f"✅ 矩阵乘：(3,2) @ (2,4) → {tuple((A @ B).shape)}")

# 4. 自动求导（PyTorch 最核心的能力）
w = torch.tensor([2.0], requires_grad=True)
loss = (w * 3).sum()        # loss = 6
loss.backward()             # 自动求导
print(f"✅ 自动求导：w.grad = {w.grad.item()}（应该是 3.0）")

# 5. 设备情况
print(f"✅ CUDA 可用：{torch.cuda.is_available()}  （False 代表用 CPU，完全正常）")

# 6. torchvision（任务3 下 MNIST 要用）
try:
    import torchvision
    print(f"✅ torchvision 版本：{torchvision.__version__}")
except ImportError:
    print("⚠️  没装 torchvision")
    print("   请运行: pip install torchvision -i https://mirrors.aliyun.com/pypi/simple/")

print("=" * 45)
print("环境检查结束。全部是 ✅ 就可以开始跑任务2 和任务3。")
