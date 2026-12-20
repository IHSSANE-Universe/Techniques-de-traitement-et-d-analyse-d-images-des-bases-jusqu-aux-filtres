import cv2
import matplotlib.pyplot as plt

# Charger l'image
image = cv2.imread("images/lena.tif")
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Appliquer le filtre median
image_mediane = cv2.medianBlur(image_rgb, 5)

# Affichage
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(image_rgb)
plt.title("Image originale")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(image_mediane)
plt.title("Filtre median")
plt.axis("off")

plt.show()

# Sauvegarder le resultat
cv2.imwrite(
    "resultats/image_mediane.png",
    cv2.cvtColor(image_mediane, cv2.COLOR_RGB2BGR)
)

print("Filtrage median termine avec succes !")
