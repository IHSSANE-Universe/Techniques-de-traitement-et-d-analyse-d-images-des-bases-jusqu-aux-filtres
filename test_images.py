import cv2
import matplotlib.pyplot as plt

noms = ["Lena", "Peppers", "Cameraman"]
fichiers = [
    "images/lena.tif",
    "images/peppers.tif",
    "images/cameraman.tif"
]

plt.figure(figsize=(12, 5))

for i in range(3):
    image = cv2.imread(fichiers[i])

    if image is None:
        print("Erreur :", fichiers[i])
        continue

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    plt.subplot(1, 3, i + 1)
    plt.imshow(image_rgb, cmap="gray")
    plt.title(noms[i])
    plt.axis("off")

plt.tight_layout()
plt.show()