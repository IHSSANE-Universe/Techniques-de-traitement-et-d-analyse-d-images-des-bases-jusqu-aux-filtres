import cv2

image = cv2.imread("images/lena.tif")

print("Dimensions :", image.shape)
print("Hauteur :", image.shape[0])
print("Largeur :", image.shape[1])
print("Canaux :", image.shape[2])
print("Type :", image.dtype)