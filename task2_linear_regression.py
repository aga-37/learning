import torch
import torch.nn as nn
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['SimHei']
plt.rcParams['axes.unicode_minus']=False
def single_feature():
    torch.manual_seed(0)
    x=torch.linspace(0,10,50).unsqueeze(1)#向数组形状中增加长度为1的维度
    y=2*x+1+torch.randn(50,1)*2
    model=nn.Linear(1,1)
    loss_fn=nn.MSELoss()
    opt=torch.optim.SGD(model.parameters(),lr=0.005)

    for epoch in range(500):
        pred=model(x)
        loss=loss_fn(pred,y)
        opt.zero_grad()
        loss.backward()
        opt.step()

    a=model.weight.item()
    b=model.bias.item()
    print(f'[单特征]学到的a={a:.3f},b={b:.3f}(真实:a=2,b=1)')
    x_new=torch.tensor([[20.0]])
    y_pred=model(x_new).item()
    print(f'[单特征]预测:x=20,y={y_pred:.3f}(理论值41)\n')

    plt.figure(figsize=(7,4))
    plt.scatter(x.numpy(),y.numpy(),s=15,label='真实数据（含噪声）')
    plt.plot(x.numpy(),model(x).detach().numpy(),color='blue',linewidth=2,label='拟合直线')
    plt.title('单特征线性回归y=ax+b')
    plt.legend()
    plt.tight_layout()
    plt.show()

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

    for epoch in range(500):
        pred = model(X)
        loss = loss_fn(pred, y)
        opt.zero_grad()
        loss.backward()
        opt.step()

    w = model.weight.detach().numpy().flatten()
    b = model.bias.item()

    print(f"learned w1={w[0]:.3f}, w2={w[1]:.3f}, b={b:.3f}")
    print("true    w1=3.000, w2=-2.000, b=5.000")

    x_new = torch.tensor([[1.0, 1.0]])
    y_pred = model(x_new).item()
    print(f"predict x=(1,1) -> y={y_pred:.3f} (expected 6.000)")


if __name__ == "__main__":
    single_feature()
    multi_feature()
