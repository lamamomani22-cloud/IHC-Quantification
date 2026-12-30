from skimage import data
import matplotlib.pyplot as plt

img = data.immunohistochemistry()
plt.imsave("original.png", img)
plt.imshow(img)
plt.show()
