import cv2
import matplotlib.pyplot as plt

# Chargement des images
image_noire = cv2.imread("resultats/image_noire.png")
image_blanche = cv2.imread("resultats/image_blanche.png")

# Vérification du chargement
print("Image noire :", image_noire is not None)
print("Image blanche :", image_blanche is not None)

# Affichage des images
plt.figure(figsize=(8, 4))

plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(image_noire, cv2.COLOR_BGR2RGB))
plt.title("Image noire")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(cv2.cvtColor(image_blanche, cv2.COLOR_BGR2RGB))
plt.title("Image blanche")
plt.axis("off")

plt.show()