import numpy as np
import cv2

image_noire = np.zeros((1024, 1024), dtype=np.uint8)
image_blanche = np.ones((1024, 1024), dtype=np.uint8) * 255

cv2.imwrite("resultats/image_noire.png", image_noire)
cv2.imwrite("resultats/image_blanche.png", image_blanche)

print("Images créées avec succès !")
