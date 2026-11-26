"""
任务2：PyTorch 线性回归实战
包含：单特征 y = a*x + b、多特征 y = a1*x1 + a2*x2 + b
并绘制拟合结果与损失下降曲线
"""
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


# ============ 一、单特征线性回归 y = a*x + b ============
def single_feature():
    torch.manual_seed(0)

    # 造数据：真实关系 a=2, b=1
    x = torch.linspace(0, 10, 50).unsqueeze(1)      # (50, 1)
    y = 2 * x + 1 + torch.randn(50, 1) * 2           # 加噪声

    model = nn.Linear(1, 1)
    loss_fn = nn.MSELoss()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)   # 学习率调大一点，收敛更快

    losses = []                                  # ★ 用来记录每轮的损失
    for epoch in range(1000):
        pred = model(x)                          # 前向
        loss = loss_fn(pred, y)                  # 算损失
        opt.zero_grad()                          # 清梯度
        loss.backward()                          # 反向
        opt.step()                               # 更新
        losses.append(loss.item())               # ★ 把这一轮的 loss 存下来

    a = model.weight.item()
    b = model.bias.item()
    print(f'【单特征】学到的 a = {a:.3f}, b = {b:.3f}    (真实: a=2, b=1)')

    x_new = torch.tensor([[20.0]])
    y_pred = model(x_new).item()
    print(f'【单特征】预测: x=20 → y={y_pred:.3f}    (理论值 41)\n')

    # ★ 左边画拟合结果，右边画损失曲线
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].scatter(x.numpy(), y.numpy(), s=15, label='真实数据（含噪声）')
    axes[0].plot(x.numpy(), model(x).detach().numpy(),
                 color='red', linewidth=2, label='拟合直线')
    axes[0].set_title('拟合结果 y = ax + b')
    axes[0].set_xlabel('x')
    axes[0].set_ylabel('y')
    axes[0].legend()

    axes[1].plot(losses, color='tab:blue')
    axes[1].set_title('损失曲线（MSE）')
    axes[1].set_xlabel('epoch')
    axes[1].set_ylabel('loss')
"""
任务2：PyTorch 线性回归实战
包含：单特征 y = a*x + b、多特征 y = a1*x1 + a2*x2 + b
并绘制拟合结果与损失下降曲线
"""
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


# ============ 一、单特征线性回归 y = a*x + b ============
def single_feature():
    torch.manual_seed(0)

    # 造数据：真实关系 a=2, b=1
    x = torch.linspace(0, 10, 50).unsqueeze(1)      # (50, 1)
    y = 2 * x + 1 + torch.randn(50, 1) * 2           # 加噪声

    model = nn.Linear(1, 1)
    loss_fn = nn.MSELoss()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)   # 学习率调大一点，收敛更快

    losses = []                                  # ★ 用来记录每轮的损失
    for epoch in range(1000):
        pred = model(x)                          # 前向
        loss = loss_fn(pred, y)                  # 算损失
        opt.zero_grad()                          # 清梯度
        loss.backward()                          # 反向
        opt.step()                               # 更新
        losses.append(loss.item())               # ★ 把这一轮的 loss 存下来

    a = model.weight.item()
    b = model.bias.item()
    print(f'【单特征】学到的 a = {a:.3f}, b = {b:.3f}    (真实: a=2, b=1)')

    x_new = torch.tensor([[20.0]])
    y_pred = model(x_new).item()
    print(f'【单特征】预测: x=20 → y={y_pred:.3f}    (理论值 41)\n')

    # ★ 左边画拟合结果，右边画损失曲线
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].scatter(x.numpy(), y.numpy(), s=15, label='真实数据（含噪声）')
    axes[0].plot(x.numpy(), model(x).detach().numpy(),
                 color='red', linewidth=2, label='拟合直线')
    axes[0].set_title('拟合结果 y = ax + b')
    axes[0].set_xlabel('x')
    axes[0].set_ylabel('y')
    axes[0].legend()

    axes[1].plot(losses, color='tab:blue')
    axes[1].set_title('损失曲线（MSE）')
    axes[1].set_xlabel('epoch')
    axes[1].set_ylabel('loss')

    plt.tight_layout()
    plt.show()


# ============ 二、多特征线性回归 y = a1*x1 + a2*x2 + b ============
def multi_feature():
    torch.manual_seed(0)

    n = 100
    X = torch.randn(n, 2)
    true_w = torch.tensor([3.0, -2.0])
    true_b = 5.0
    y = (X @ true_w + true_b).unsqueeze(1)
    y = y + torch.randn(n, 1) * 0.5

    model = nn.Linear(2, 1)
    loss_fn = nn.MSELoss()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)

    losses = []                                  # ★ 记录损失
    for epoch in range(500):
        pred = model(X)
        loss = loss_fn(pred, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())               # ★ 存下来

    w = model.weight.detach().numpy().flatten()
    b = model.bias.item()
    print(f'【多特征】学到的 a1 = {w[0]:.3f}, a2 = {w[1]:.3f}, b = {b:.3f}')
    print(f'【多特征】真实 a1 = 3, a2 = -2, b = 5')

    x_new = torch.tensor([[1.0, 1.0]])
    print(f'【多特征】预测: x1=1, x2=1 → y={model(x_new).item():.3f}    (理论值 6)\n')

    # ★ 损失曲线
    plt.figure(figsize=(6, 4))
    plt.plot(losses, color='tab:green')
    plt.title('多特征线性回归的损失曲线')
    plt.xlabel('epoch')
    plt.ylabel('loss')
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    single_feature()
    multi_feature()
    
    plt.tight_layout()
    plt.show()