import cv2
import matplotlib.pyplot as plt

# Charger l'image
image = cv2.imread("images/lena.tif")

# Conversion en niveaux de gris
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Detection des contours avec Canny
contours = cv2.Canny(gray, 100, 200)

# Affichage
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(gray, cmap="gray")
plt.title("Image originale en Gray")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(contours, cmap="gray")
plt.title("Detection des contours - Canny")
plt.axis("off")

plt.show()

# Sauvegarder le resultat
cv2.imwrite("resultats/contours_lena.png", contours)

print("Detection des contours terminee !")
