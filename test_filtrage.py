import cv2
import matplotlib.pyplot as plt

# Charger l'image
image = cv2.imread("images/lena.tif")

# Conversion BGR vers RGB
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Appliquer le filtre gaussien
image_floue = cv2.GaussianBlur(image_rgb, (5, 5), 0)

# Affichage
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(image_rgb)
plt.title("Image originale")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(image_floue)
plt.title("Image apres filtrage gaussien")
plt.axis("off")

plt.show()

# Sauvegarder le resultat
cv2.imwrite(
    "resultats/image_gaussienne.png",
    cv2.cvtColor(image_floue, cv2.COLOR_RGB2BGR)
)

print("Filtrage gaussien termine avec succes !")
