import cv2
import matplotlib.pyplot as plt

image = cv2.imread("images/peppers.tif")

rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(rgb)
plt.title("Image en espace RGB")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(hsv)
plt.title("Image en espace HSV")
plt.axis("off")

plt.show()

print("Dimensions RGB :", rgb.shape)
print("Dimensions HSV :", hsv.shape)
