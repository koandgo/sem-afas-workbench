"""The search's sharpness value alone: same lines as baselines/sharpness_bank.py for lmin2 (weakest-direction edge energy after a 2 px blur)."""
import cv2, numpy as np
def lmin2(img):
    b = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 2.0); gx, gy = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3)
    xx, xy, yy = float((gx * gx).mean()), float((gx * gy).mean()), float((gy * gy).mean()); return (xx + yy) / 2 - np.sqrt(((xx - yy) / 2) ** 2 + xy ** 2)
