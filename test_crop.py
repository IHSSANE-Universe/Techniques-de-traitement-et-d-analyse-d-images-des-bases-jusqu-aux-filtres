import cv2
import matplotlib.pyplot as plt

image = cv2.imread("images/lena.tif")
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Extraction d'une région
crop = image[100:300, 100:300]

plt.figure(figsize=(8, 4))

plt.subplot(1, 2, 1)
plt.imshow(image)
plt.title("Image originale")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(crop)
plt.title("Image recadree")
plt.axis("off")

plt.show()

print("Dimensions du crop :", crop.shape)