import cv2

image = cv2.imread("images/lena.tif")

# Accès à un pixel
pixel = image[100, 100]

print("Pixel (100,100) en BGR :", pixel)

# Valeurs des canaux
print("Bleu :", pixel[0])
print("Vert :", pixel[1])
print("Rouge :", pixel[2])