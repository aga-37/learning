import matplotlib.pyplot as plt
import numpy as np
plt.rcParams['font.sans-serif']=['SimHei']#中文正常显示
# fig 是整张画布，axes 是里面一个个小格子（1行2列）
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

x = np.linspace(0, 5, 30)

axes[0].plot(x, x**2)              # 左边格子画二次函数
axes[0].set_title('平方')

axes[1].plot(x, x**3)              # 右边格子画三次函数
axes[1].set_title('立方')

plt.savefig('my_plot.png', dpi=150)   # 保存成图片文件，dpi 越高越清晰
plt.show()