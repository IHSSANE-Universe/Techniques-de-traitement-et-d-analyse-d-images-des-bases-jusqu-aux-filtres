import cv2
import matplotlib.pyplot as plt

# Charger l'image
image = cv2.imread("images/lena.tif")

# Conversion en niveaux de gris
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Binarisation avec un seuil de 127
seuil, image_binaire = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

# Affichage
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(gray, cmap="gray")
plt.title("Image Grayscale")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(image_binaire, cmap="gray")
plt.title("Image Binaire")
plt.axis("off")

plt.show()

print("Seuil utilisé :", seuil)
print("Dimensions :", image_binaire.shape)
