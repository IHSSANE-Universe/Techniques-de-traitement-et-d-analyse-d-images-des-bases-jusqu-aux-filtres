import cv2
import matplotlib.pyplot as plt

image = cv2.imread("images/lena.tif")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Image originale")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(gray, cmap="gray")
plt.title("Image en niveaux de gris")
plt.axis("off")

plt.show()

print("Dimensions Gray :", gray.shape)
