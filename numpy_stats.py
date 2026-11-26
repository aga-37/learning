import numpy as np

x = np.array([[1, 2, 3],
              [4, 5, 6]])

print("x:\n", x)
print("shape:", x.shape, "ndim:", x.ndim)

print("\nsum:", x.sum())
print("mean:", x.mean())
print("max:", x.max(), "min:", x.min())
print("std:", x.std())
print("var:", x.var())
print("prod:", x.prod())

print("\nsum axis=0:", x.sum(axis=0))
print("mean axis=0:", x.mean(axis=0))
print("sum axis=1:", x.sum(axis=1))
print("mean axis=1:", x.mean(axis=1))

print("\nargmax flat:", x.argmax())
print("argmin axis=0:", x.argmin(axis=0))
print("argmax axis=1:", x.argmax(axis=1))

print("\ncumsum:", x.cumsum())
print("cumsum axis=0:\n", x.cumsum(axis=0))

print("\nmedian:", np.median(x))
print("percentile 50:", np.percentile(x, 50))

scores = np.array([55, 72, 38, 91, 64, 47, 88])
print("\nscores:", scores)
print("pass rate (>60):", (scores > 60).mean())
print("passed count:", (scores > 60).sum())

X = np.array([[170, 65],
              [175, 70],
              [180, 75],
              [165, 60]])
mu = X.mean(axis=0)
sigma = X.std(axis=0)
Z = (X - mu) / sigma
print("\nmu:", mu)
print("sigma:", sigma)
print("Z:\n", Z)
print("Z mean:", Z.mean(axis=0))
print("Z std:", Z.std(axis=0))
