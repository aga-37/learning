import numpy as np 
#a=np.array([1,2,3])
m=np.array([[1,2,3],[4,5,6]])

#z=np.zeros((2,3))
#=np.ones((3,3))
#e=np.eye(3) #3*3单位矩阵
#seq=np.arange(0,10,2)#range
#lin=np.linspace(0,1,5)#5等分
#print(a)
#print(e)

#x=np.array([[1,2,3],[4,5,6]])
#y=np.arry([10,20,30])
#print(x+y)

print(m.sum(axis=0))
print(m.sum(axis=1)) 


import matplotlib
print(matplotlib.__version__)