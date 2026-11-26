"""
任务3：MNIST 手写数字分类
模型：全连接神经网络 784 → 128 → 10
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ============ 1. 数据 ============
transform = transforms.ToTensor()      # 图片 → 0~1 的张量

train_ds = datasets.MNIST('./data', train=True,  download=True, transform=transform)
test_ds  = datasets.MNIST('./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)   # 训练集打乱
test_loader  = DataLoader(test_ds,  batch_size=64)                  # 测试集不用打乱

# ============ 2. 网络 ============
model = nn.Sequential(
    nn.Flatten(),              # (64,1,28,28) → (64,784)
    nn.Linear(784, 128),       # 第一层：784 → 128
    nn.ReLU(),                 # 激活，引入非线性
    nn.Linear(128, 10),        # 第二层：128 → 10 个类别分数
)

# ============ 3. 损失与优化器 ============
loss_fn = nn.CrossEntropyLoss()                       # 内部含 softmax
opt = torch.optim.Adam(model.parameters(), lr=0.001)  # Adam 比 SGD 收敛快

# ============ 4. 训练 ============
epochs = 3
for epoch in range(epochs):
    model.train()                        # 训练模式
    running_loss = 0.0

    for images, labels in train_loader:
        out = model(images)              # ① 前向
        loss = loss_fn(out, labels)      # ② 算损失
        opt.zero_grad()                  # ③ 清梯度
        loss.backward()                  # ④ 反向求梯度
        opt.step()                       # ⑤ 更新参数
        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)
    print(f'第 {epoch+1}/{epochs} 轮，平均 loss = {avg_loss:.4f}')

# ============ 5. 测试（推理） ============
model.eval()                              # 评估模式
correct, total = 0, 0

with torch.no_grad():                     # 关闭梯度
    for images, labels in test_loader:
        out = model(images)               # 前向
        pred = out.argmax(dim=1)          # 10个分数 → 1个类别
        correct += (pred == labels).sum().item()
        total += labels.size(0)

print(f'\n测试集准确率：{correct}/{total} = {correct/total:.2%}')

# ============ 6. 单张预测演示 ============
img, label = test_ds[0]
with torch.no_grad():
    out = model(img.unsqueeze(0))         # 加一维 batch
    pred = out.argmax(dim=1).item()
print(f'单张预测：模型猜 {pred}，正确答案 {label}')
