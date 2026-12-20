
import cv2
import numpy as np
import matplotlib.pyplot as plt

# =====================================
# 1. Chargement de l'image
# =====================================

image = cv2.imread("images/lena.tif")

if image is None:
    raise FileNotFoundError(
        "Image lena.tif introuvable dans le dossier images"
    )

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

image_gris = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

print("Dimensions de l'image :", image.shape)
print("Type de l'image :", image.dtype)
print("Valeur minimale :", image.min())
print("Valeur maximale :", image.max())


# =====================================
# 2. Image en niveaux de gris et binarisation
# =====================================

_, image_binaire = cv2.threshold(
    image_gris, 127, 255, cv2.THRESH_BINARY
)

plt.figure(figsize=(12, 5))

plt.subplot(1, 3, 1)
plt.imshow(image_rgb)
plt.title("Image originale RGB")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(image_gris, cmap="gray")
plt.title("Image en niveaux de gris")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(image_binaire, cmap="gray")
plt.title("Image binaire - seuil 127")
plt.axis("off")

plt.tight_layout()
plt.show()


# =====================================
# 3. Composantes RGB
# =====================================

R = image_rgb[:, :, 0]
G = image_rgb[:, :, 1]
B = image_rgb[:, :, 2]

plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(image_rgb)
plt.title("Image originale RGB")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(R, cmap="gray")
plt.title("Composante Rouge (R)")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(G, cmap="gray")
plt.title("Composante Verte (G)")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(B, cmap="gray")
plt.title("Composante Bleue (B)")
plt.axis("off")

plt.tight_layout()
plt.show()


# =====================================
# 4. Conversion RGB vers HSV avec OpenCV
# =====================================

image_hsv = cv2.cvtColor(
    image_rgb, cv2.COLOR_RGB2HSV
)

H = image_hsv[:, :, 0]
S = image_hsv[:, :, 1]
V = image_hsv[:, :, 2]

plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(image_rgb)
plt.title("Image originale")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(H, cmap="gray")
plt.title("Hue (Teinte)")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(S, cmap="gray")
plt.title("Saturation")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(V, cmap="gray")
plt.title("Value (Luminosite)")
plt.axis("off")

plt.tight_layout()
plt.show()


# =====================================
# 5. Conversion manuelle RGB vers HSV
# =====================================

def conversion_manuelle_hsv(image):

    rgb = image.astype(float) / 255.0

    R = rgb[:, :, 0]
    G = rgb[:, :, 1]
    B = rgb[:, :, 2]

    Cmax = np.max(rgb, axis=2)
    Cmin = np.min(rgb, axis=2)
    delta = Cmax - Cmin

    H = np.zeros_like(Cmax)
    S = np.zeros_like(Cmax)
    V = Cmax.copy()

    masque = delta != 0

    rouge = masque & (Cmax == R)
    vert = masque & (Cmax == G)
    bleu = masque & (Cmax == B)

    H[rouge] = 60 * (
        ((G[rouge] - B[rouge]) / delta[rouge]) % 6
    )

    H[vert] = 60 * (
        ((B[vert] - R[vert]) / delta[vert]) + 2
    )

    H[bleu] = 60 * (
        ((R[bleu] - G[bleu]) / delta[bleu]) + 4
    )

    S[Cmax != 0] = (
        delta[Cmax != 0] / Cmax[Cmax != 0]
    )

    H = H / 2
    S = S * 255
    V = V * 255

    hsv = np.stack((H, S, V), axis=2)

    return hsv.astype(np.uint8)


image_hsv_manuelle = conversion_manuelle_hsv(image_rgb)


# =====================================
# 6. Comparaison OpenCV et HSV manuel
# =====================================

# Conversion HSV vers RGB pour afficher correctement les couleurs
hsv_opencv_rgb = cv2.cvtColor(
    image_hsv, cv2.COLOR_HSV2RGB
)

hsv_manuel_rgb = cv2.cvtColor(
    image_hsv_manuelle, cv2.COLOR_HSV2RGB
)

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(image_rgb)
plt.title("Image originale")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(hsv_opencv_rgb)
plt.title("HSV avec OpenCV")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(hsv_manuel_rgb)
plt.title("HSV manuel")
plt.axis("off")

plt.tight_layout()
plt.show()

difference = cv2.absdiff(
    image_hsv, image_hsv_manuelle
)

print(
    "Difference moyenne entre OpenCV et HSV manuel :",
    np.mean(difference)
)


# =====================================
# 7. Sous-échantillonnage
# =====================================

facteurs = [1, 2, 4, 8]

plt.figure(figsize=(12, 5))

for i, facteur in enumerate(facteurs):

    hauteur = image_gris.shape[0] // facteur
    largeur = image_gris.shape[1] // facteur

    image_reduite = cv2.resize(
        image_gris,
        (largeur, hauteur),
        interpolation=cv2.INTER_NEAREST
    )

    plt.subplot(1, 4, i + 1)
    plt.imshow(image_reduite, cmap="gray")
    plt.title(
        f"Facteur {facteur}\n{largeur}x{hauteur}"
    )
    plt.axis("off")

plt.tight_layout()
plt.show()


# =====================================
# 8. Quantification
# =====================================

bits = [8, 4, 2, 1]

plt.figure(figsize=(12, 5))

for i, n in enumerate(bits):

    niveaux = 2 ** n

    image_quantifiee = (
        np.floor(image_gris / 256 * niveaux)
        * (255 / (niveaux - 1))
    )

    image_quantifiee = np.clip(
        image_quantifiee, 0, 255
    ).astype(np.uint8)

    plt.subplot(1, 4, i + 1)
    plt.imshow(image_quantifiee, cmap="gray")
    plt.title(f"{n} bits\n{niveaux} niveaux")
    plt.axis("off")

plt.tight_layout()
plt.show()


# =====================================
# 9. Génération de bruit
# =====================================

def bruit_gaussien(img, sigma):

    bruit = np.random.normal(
        0, sigma, img.shape
    )

    image_bruitee = (
        img.astype(np.float32) + bruit
    )

    image_bruitee = np.clip(
        image_bruitee, 0, 255
    )

    return image_bruitee.astype(np.uint8)


def bruit_poivre_sel(img, p):

    image_bruitee = img.copy()

    nombre_pixels = img.size
    nombre_bruits = int(
        nombre_pixels * p / 100
    )

    indices = np.random.choice(
        nombre_pixels,
        nombre_bruits,
        replace=False
    )

    moitie = nombre_bruits // 2

    image_bruitee.flat[indices[:moitie]] = 0
    image_bruitee.flat[indices[moitie:]] = 255

    return image_bruitee


image_gaussienne = bruit_gaussien(
    image_gris, 25
)

image_poivre_sel = bruit_poivre_sel(
    image_gris, 5
)

plt.figure(figsize=(12, 5))

plt.subplot(1, 3, 1)
plt.imshow(image_gris, cmap="gray")
plt.title("Image originale")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(image_gaussienne, cmap="gray")
plt.title("Bruit gaussien (sigma=25)")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(image_poivre_sel, cmap="gray")
plt.title("Bruit poivre et sel (p=5%)")
plt.axis("off")

plt.tight_layout()
plt.show()


# =====================================
# 10. Filtre moyenneur
# =====================================

def filtre_moyenneur(img, connectivite):

    hauteur, largeur = img.shape
    resultat = img.copy()

    for i in range(1, hauteur - 1):
        for j in range(1, largeur - 1):

            if connectivite == 4:

                voisins = [
                    img[i, j],
                    img[i-1, j],
                    img[i+1, j],
                    img[i, j-1],
                    img[i, j+1]
                ]

            elif connectivite == 8:

                voisins = img[
                    i-1:i+2, j-1:j+2
                ].flatten()

            else:
                raise ValueError(
                    "Connectivite doit être 4 ou 8"
                )

            resultat[i, j] = np.mean(voisins)

    return resultat.astype(np.uint8)


image_moyenneur_4 = filtre_moyenneur(
    image_gris, 4
)

image_moyenneur_8 = filtre_moyenneur(
    image_gris, 8
)

plt.figure(figsize=(12, 5))

plt.subplot(1, 3, 1)
plt.imshow(image_gris, cmap="gray")
plt.title("Image originale")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(image_moyenneur_4, cmap="gray")
plt.title("Filtre moyenneur - Connectivite 4")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(image_moyenneur_8, cmap="gray")
plt.title("Filtre moyenneur - Connectivite 8")
plt.axis("off")

plt.tight_layout()
plt.show()


# =====================================
# 11. Filtre gaussien
# =====================================

valeurs_sigma = [0.5, 1, 2, 4]

plt.figure(figsize=(12, 8))

for i, sigma in enumerate(valeurs_sigma):

    image_gaussienne_filtre = cv2.GaussianBlur(
        image_gris,
        (0, 0),
        sigmaX=sigma
    )

    plt.subplot(2, 2, i + 1)
    plt.imshow(
        image_gaussienne_filtre,
        cmap="gray"
    )
    plt.title(
        f"Filtre gaussien - Sigma = {sigma}"
    )
    plt.axis("off")

plt.tight_layout()
plt.show()


# =====================================
# 12. Filtre conservatif
# =====================================

def filtre_conservatif(img):

    hauteur, largeur = img.shape
    resultat = img.copy()

    for i in range(1, hauteur - 1):
        for j in range(1, largeur - 1):

            voisins = img[
                i-1:i+2, j-1:j+2
            ].flatten()

            voisins = np.delete(voisins, 4)

            minimum = np.min(voisins)
            maximum = np.max(voisins)

            if img[i, j] < minimum:
                resultat[i, j] = minimum

            elif img[i, j] > maximum:
                resultat[i, j] = maximum

    return resultat.astype(np.uint8)


image_conservative = filtre_conservatif(
    image_gris
)

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(image_gris, cmap="gray")
plt.title("Image originale")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(image_conservative, cmap="gray")
plt.title("Filtre conservatif")
plt.axis("off")

plt.tight_layout()
plt.show()


# =====================================
# 13. Filtre médian
# =====================================

def filtre_median_manuel(img):

    hauteur, largeur = img.shape
    resultat = img.copy()

    for i in range(1, hauteur - 1):
        for j in range(1, largeur - 1):

            voisinage = img[
                i-1:i+2, j-1:j+2
            ]

            resultat[i, j] = np.median(voisinage)

    return resultat.astype(np.uint8)


image_median_manuel = filtre_median_manuel(
    image_gris
)

image_median_opencv = cv2.medianBlur(
    image_gris, 3
)

plt.figure(figsize=(12, 5))

plt.subplot(1, 3, 1)
plt.imshow(image_gris, cmap="gray")
plt.title("Image originale")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(image_median_manuel, cmap="gray")
plt.title("Filtre median manuel")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(image_median_opencv, cmap="gray")
plt.title("Filtre median OpenCV")
plt.axis("off")

plt.tight_layout()
plt.show()


# =====================================
# 14. Calcul du PSNR
# =====================================

def psnr(image_originale, image_filtre):

    image_originale = image_originale.astype(
        np.float32
    )

    image_filtre = image_filtre.astype(
        np.float32
    )

    mse = np.mean(
        (image_originale - image_filtre) ** 2
    )

    if mse == 0:
        return float("inf")

    return 10 * np.log10(
        (255 ** 2) / mse
    )


# =====================================
# 15. Application des filtres aux images bruitées
# =====================================

# Bruit gaussien

gaussien_moy4 = filtre_moyenneur(
    image_gaussienne, 4
)

gaussien_moy8 = filtre_moyenneur(
    image_gaussienne, 8
)

gaussien_g3 = cv2.GaussianBlur(
    image_gaussienne, (3, 3), 0
)

gaussien_g5 = cv2.GaussianBlur(
    image_gaussienne, (5, 5), 0
)

gaussien_med = filtre_median_manuel(
    image_gaussienne
)

gaussien_cons = filtre_conservatif(
    image_gaussienne
)


# Bruit poivre et sel

poivre_moy4 = filtre_moyenneur(
    image_poivre_sel, 4
)

poivre_moy8 = filtre_moyenneur(
    image_poivre_sel, 8
)

poivre_g3 = cv2.GaussianBlur(
    image_poivre_sel, (3, 3), 0
)

poivre_g5 = cv2.GaussianBlur(
    image_poivre_sel, (5, 5), 0
)

poivre_med = filtre_median_manuel(
    image_poivre_sel
)

poivre_cons = filtre_conservatif(
    image_poivre_sel
)


# =====================================
# 16. Tableau comparatif des PSNR
# =====================================

resultats_psnr = {
    "Filtre moyenneur 4": [
        psnr(image_gris, gaussien_moy4),
        psnr(image_gris, poivre_moy4)
    ],

    "Filtre moyenneur 8": [
        psnr(image_gris, gaussien_moy8),
        psnr(image_gris, poivre_moy8)
    ],

    "Gaussien 3x3": [
        psnr(image_gris, gaussien_g3),
        psnr(image_gris, poivre_g3)
    ],

    "Gaussien 5x5": [
        psnr(image_gris, gaussien_g5),
        psnr(image_gris, poivre_g5)
    ],

    "Median": [
        psnr(image_gris, gaussien_med),
        psnr(image_gris, poivre_med)
    ],

    "Conservatif": [
        psnr(image_gris, gaussien_cons),
        psnr(image_gris, poivre_cons)
    ]
}

print("\n========================================")
print("       TABLEAU COMPARATIF DES PSNR")
print("========================================")

print(
    f"{'Filtre':<25}"
    f"{'Bruit gaussien':>18}"
    f"{'Poivre et sel':>18}"
)

print("-" * 61)

for nom, valeurs in resultats_psnr.items():

    print(
        f"{nom:<25}"
        f"{valeurs[0]:>18.2f}"
        f"{valeurs[1]:>18.2f}"
    )


# =====================================
# 17. Comparaison visuelle 2x5
# =====================================

filtres_gaussien = [
    gaussien_moy8,
    gaussien_g3,
    gaussien_med,
    gaussien_cons
]

filtres_poivre = [
    poivre_moy8,
    poivre_g3,
    poivre_med,
    poivre_cons
]

noms_filtres = [
    "Moyenneur 8",
    "Gaussien 3x3",
    "Median",
    "Conservatif"
]

plt.figure(figsize=(16, 8))

# Première ligne : bruit gaussien

images_ligne1 = [
    image_gaussienne
] + filtres_gaussien

psnr_ligne1 = [
    psnr(image_gris, image_gaussienne)
] + [
    psnr(image_gris, img)
    for img in filtres_gaussien
]

noms_ligne1 = [
    "Bruit gaussien"
] + noms_filtres

for i in range(5):

    plt.subplot(2, 5, i + 1)

    plt.imshow(
        images_ligne1[i],
        cmap="gray"
    )

    plt.title(
        f"{noms_ligne1[i]}\nPSNR = {psnr_ligne1[i]:.2f} dB"
    )

    plt.axis("off")


# Deuxième ligne : bruit poivre et sel

images_ligne2 = [
    image_poivre_sel
] + filtres_poivre

psnr_ligne2 = [
    psnr(image_gris, image_poivre_sel)
] + [
    psnr(image_gris, img)
    for img in filtres_poivre
]

noms_ligne2 = [
    "Bruit poivre et sel"
] + noms_filtres

for i in range(5):

    plt.subplot(2, 5, i + 6)

    plt.imshow(
        images_ligne2[i],
        cmap="gray"
    )

    plt.title(
        f"{noms_ligne2[i]}\nPSNR = {psnr_ligne2[i]:.2f} dB"
    )

    plt.axis("off")

plt.tight_layout()
plt.show()
