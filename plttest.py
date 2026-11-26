import matplotlib.pyplot as plt
import numpy as np
plt.rcParams['font.sans-serif']=['SimHei']#中文正常显示
plt.rcParams['axes.unicode_minus']=False#负号正常显示
x=np.linspace(0,10,20)#（0，10）均匀取20点
y=np.sin(x)#算每点正弦值

plt.plot(x,y,
      color='green',#颜色
      linewidth=2, #粗细
      linestyle='-',#虚线
      marker='.',#数据点
      label='myline')#图例名字
plt.title('正弦曲线')#标题
plt.xlabel('x')#横标签
plt.ylabel('sin(x)')#纵标签
plt.legend()#显示图例
plt.show()#显示出来