%pip install rasterio

import numpy as np
import os.path
import matplotlib.pyplot as plt
import rasterio
from rasterio.plot import show

fname_img = "L1C_T11SNA_A036775_20220707T184157.tif"

img = rasterio.open(fname_img)

os.path.isfile(fname_img)

img = rasterio.open(fname_img)

show(img)

type(img)

I = img.read()

I.shape

type(I)

I = np.swapaxes(I, 0, 2)

I.shape

X = I.reshape((5490*5490, 3))

X.shape

I[0,1, :]

X[1, :]

I[1, 0, :]

X[5490, :]

from sklearn.decomposition import PCA
pca = PCA(n_components=3)
pca.fit(X)

print(pca.components_)

x1 = pca.components_[:,0]
x2 = pca.components_[:,1]
np.dot(x1, x1)

np.dot(x1, x2)

print(pca.explained_variance_)

plt.plot(np.arange(3)+1, pca.explained_variance_, 'bo-')

X_pca = pca.transform(X)

X_pca.shape

plt.scatter(X_pca[:, 0], X_pca[:, 1], marker='.', alpha=0.2)

plt.scatter(X_pca[:, 0], X_pca[:, 2], marker='.', alpha=0.2)

I_pca = X_pca.reshape(5490, 5490, 3)
I_pca = np.swapaxes(I_pca, 0, 1)

plt.imshow(I_pca[:,:,0], cmap='jet', vmin=-200, vmax=200)
plt.show()

plt.imshow(I_pca[:,:,1], cmap='jet', vmin=-30, vmax=50)
plt.show()

plt.imshow(I_pca[:,:,2], cmap='jet', vmin=-30, vmax=30)
plt.show()

plt.imshow(I_pca)
plt.show()