import cv2
import numpy as np
import matplotlib.pyplot as plt

# Charger l'image
image = cv2.imread("images/peppers.tif")

# Conversion BGR vers HSV
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# Définir la plage de couleur rouge
lower_red1 = np.array([0, 100, 100])
upper_red1 = np.array([10, 255, 255])

lower_red2 = np.array([160, 100, 100])
upper_red2 = np.array([180, 255, 255])

# Créer les masques
mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

mask = cv2.bitwise_or(mask1, mask2)

# Extraire les zones rouges
resultat = cv2.bitwise_and(image, image, mask=mask)

# Affichage
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Image originale")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(cv2.cvtColor(resultat, cv2.COLOR_BGR2RGB))
plt.title("Segmentation des zones rouges")
plt.axis("off")

plt.show()

cv2.imwrite("resultats/segmentation_rouge.png", resultat)

print("Segmentation terminee avec succes !")
