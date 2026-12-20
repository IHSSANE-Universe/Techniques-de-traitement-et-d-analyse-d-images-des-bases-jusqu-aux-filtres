import cv2
import matplotlib.pyplot as plt

# Charger une image
image = cv2.imread("resultats/image_blanche.png")

# Conversion BGR vers RGB
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

print("Dimensions :", image.shape)
print("Conversion BGR vers RGB réussie !")

# Affichage
plt.imshow(image_rgb)
plt.title("Image RGB")
plt.axis("off")
plt.show()