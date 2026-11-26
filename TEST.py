import numpy as np
x=np.array([1,2,3,4,5])
x.sum()#求和  与np.sum(x)等价
x.mean()#平均值
x.max()/x.min()#最大/最小
x.std()#标准差
x.var()#方差
np.median(x)#中位数
x.prod()#所有数相乘
x.cumsum()#累加
x.argmax()#最大值的位置
x.argmin()#最小值的位置