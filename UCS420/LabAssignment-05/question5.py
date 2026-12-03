import numpy as np

ucs420_harsh = np.array([[10, 20, 30, 40],
                         [50, 60, 70, 80],
                         [90, 15, 20, 35]])
print("ucs420_harsh =\n", ucs420_harsh)

print(f"\n  {'Mean':16}: {ucs420_harsh.mean()}")
print(f"  {'Median':16}: {np.median(ucs420_harsh)}")
print(f"  {'Max':16}: {ucs420_harsh.max()}")
print(f"  {'Min':16}: {ucs420_harsh.min()}")
print(f"  {'Unique elements':16}: {np.unique(ucs420_harsh)}")

reshaped_ucs420_harsh = ucs420_harsh.reshape(4, 3)
print("\nreshaped_ucs420_harsh (4 x 3) =\n", reshaped_ucs420_harsh)

resized_ucs420_harsh = np.resize(ucs420_harsh, (2, 3))
print("\nresized_ucs420_harsh (2 x 3) =\n", resized_ucs420_harsh)
