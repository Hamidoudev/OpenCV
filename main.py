import cv2

img = cv2.imread("images/image.jpg")

if img is None:
    raise FileNotFoundError("Image introuvable")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# ORB
orb = cv2.ORB_create(nfeatures=1000)
kp_orb = orb.detect(gray, None)

result_orb = cv2.drawKeypoints(
    img, kp_orb, None, color=(0, 255, 0)
)

cv2.imwrite("resultats/orb.jpg", result_orb)

# SIFT
sift = cv2.SIFT_create(nfeatures=1000)
kp_sift = sift.detect(gray, None)

result_sift = cv2.drawKeypoints(
    img, kp_sift, None,
    flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
)

cv2.imwrite("resultats/sift.jpg", result_sift)

print("Points ORB :", len(kp_orb))
print("Points SIFT :", len(kp_sift))


#Question 2 : HSV

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

cv2.imwrite("resultats/grayscale.jpg", gray)

# Pour HSV, on convertit en image BGR pour pouvoir la visualiser
hsv_visual = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
cv2.imwrite("resultats/hsv_visual.jpg", hsv_visual)

#Question 3: contour canny

blur = cv2.GaussianBlur(gray, (5, 5), 0)

edges = cv2.Canny(blur, 100, 200)

cv2.imwrite("resultats/canny.jpg", edges)

#Question 4: retourner l'image

flip_right = cv2.flip(img, 1)
cv2.imwrite("resultats/flip_right.jpg", flip_right)

flip_bottom = cv2.flip(img, 0)
cv2.imwrite("resultats/flip_bottom.jpg", flip_bottom)

h, w = img.shape[:2]
M = cv2.getRotationMatrix2D(
    (w / 2, h / 2), 45, 1
)
rotated = cv2.warpAffine(img, M, (w, h))
cv2.imwrite("resultats/rotated.jpg", rotated)

M = cv2.getRotationMatrix2D((100, 150), 30, 1)
rotated_point = cv2.warpAffine(
    img, M, (img.shape[1], img.shape[0])
)

h, w = img.shape[:2]

M = cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1)
M[0, 2] += 10

shifted = cv2.warpAffine(img, M, (w, h))

cv2.imwrite("resultats/shifted.jpg", shifted)

#Question 5: luminosité de l'image

import numpy as np

# Luminosité
bright = cv2.convertScaleAbs(img, alpha=1.0, beta=40)

# Contraste
contrast = cv2.convertScaleAbs(img, alpha=1.5, beta=0)

# Gamma
gamma = 1.5
table = np.array([
    ((i / 255.0) ** (1 / gamma)) * 255
    for i in range(256)
]).clip(0, 255).astype("uint8")

gamma_img = cv2.LUT(img, table)

cv2.imwrite("resultats/brightness.jpg", bright)
cv2.imwrite("resultats/contrast.jpg", contrast)
cv2.imwrite("resultats/gamma.jpg", gamma_img)

#Question 6: Histogramme

equalized = cv2.equalizeHist(gray)

cv2.imwrite("resultats/histogram_equalized.jpg", equalized)

#Question 7: image chaude et froide

# OpenCV utilise l'ordre BGR : bleu, vert, rouge
warm = img.astype(np.int16)
warm[:, :, 2] += 25  # Rouge
warm[:, :, 0] -= 15  # Bleu
warm = np.clip(warm, 0, 255).astype(np.uint8)

cold = img.astype(np.int16)
cold[:, :, 0] += 25  # Bleu
cold[:, :, 2] -= 15  # Rouge
cold = np.clip(cold, 0, 255).astype(np.uint8)

cv2.imwrite("resultats/warm.jpg", warm)
cv2.imwrite("resultats/cold.jpg", cold)

#Question 8: palettes de couleurs

palette = cv2.applyColorMap(gray, cv2.COLORMAP_JET)

cv2.imwrite("resultats/palette.jpg", palette)

#Question 9: binarisation

_, binary = cv2.threshold(
    gray, 127, 255, cv2.THRESH_BINARY
)

# Détection des contours sur l'image binaire
contours, hierarchy = cv2.findContours(
    binary.copy(),
    cv2.RETR_TREE,
    cv2.CHAIN_APPROX_SIMPLE
)

contour_img = img.copy()
cv2.drawContours(
    contour_img, contours, -1, (0, 255, 0), 2
)

cv2.imwrite("resultats/binary.jpg", binary)
cv2.imwrite("resultats/contours_binary.jpg", contour_img)

#Question 10: détection de contours avec Sobel & Laplacian

sobel_x = cv2.Sobel(
    gray, cv2.CV_64F, 1, 0, ksize=3
)
sobel_y = cv2.Sobel(
    gray, cv2.CV_64F, 0, 1, ksize=3
)

sobel = cv2.magnitude(sobel_x, sobel_y)
sobel = cv2.normalize(
    sobel, None, 0, 255, cv2.NORM_MINMAX
).astype(np.uint8)

laplacian = cv2.Laplacian(gray, cv2.CV_64F)
laplacian = cv2.convertScaleAbs(laplacian)

cv2.imwrite("resultats/sobel.jpg", sobel)
cv2.imwrite("resultats/laplacian.jpg", laplacian)

#Question 11: flouer 

blurred = cv2.GaussianBlur(img, (15, 15), 0)

cv2.imwrite("resultats/blur.jpg", blurred)

#Question 12: filtrage  par fourier

# Conversion en flottants
f = np.fft.fft2(gray)
fshift = np.fft.fftshift(f)

h, w = gray.shape
cy, cx = h // 2, w // 2
radius = min(h, w) // 8

Y, X = np.ogrid[:h, :w]
distance = np.sqrt((X - cx)**2 + (Y - cy)**2)

# Masque des basses fréquences
low_mask = (distance <= radius).astype(np.float32)

# Masque des hautes fréquences
high_mask = 1.0 - low_mask

# Reconstruction
low_freq = np.abs(np.fft.ifft2(
    np.fft.ifftshift(fshift * low_mask)
))

high_freq = np.abs(np.fft.ifft2(
    np.fft.ifftshift(fshift * high_mask)
))

low_freq = cv2.normalize(
    low_freq, None, 0, 255, cv2.NORM_MINMAX
).astype(np.uint8)

high_freq = cv2.normalize(
    high_freq, None, 0, 255, cv2.NORM_MINMAX
).astype(np.uint8)

cv2.imwrite("resultats/fourier_low.jpg", low_freq)
cv2.imwrite("resultats/fourier_high.jpg", high_freq)

#Question 13: erosion et dilatation

kernel = np.ones((3, 3), np.uint8)

eroded = cv2.erode(binary, kernel, iterations=1)
dilated = cv2.dilate(binary, kernel, iterations=1)

cv2.imwrite("resultats/erosion.jpg", eroded)
cv2.imwrite("resultats/dilation.jpg", dilated)