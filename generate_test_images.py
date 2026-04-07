"""
Generate synthetic fabric test images for demonstration.
Creates both defective and non-defective samples.
"""

import cv2
import numpy as np
import os

os.makedirs("test_images", exist_ok=True)


def create_uniform_fabric(size=256):
    """Simulate a clean, uniform woven fabric."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    # Weave pattern
    for i in range(size):
        for j in range(size):
            r = 140 + 15 * np.sin(i * 0.3) * np.cos(j * 0.3)
            g = 110 + 10 * np.sin(i * 0.3 + 1) * np.cos(j * 0.3 + 1)
            b = 85 + 8 * np.sin(i * 0.25) * np.cos(j * 0.25)
            img[i, j] = [int(b), int(g), int(r)]
    img = cv2.GaussianBlur(img, (3, 3), 0.5)
    noise = np.random.normal(0, 4, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


def create_torn_fabric(size=256):
    """Simulate fabric with a tear/hole defect."""
    img = create_uniform_fabric(size)
    # Add diagonal tear
    pts = np.array([[80, 60], [120, 90], [140, 130], [100, 170]], np.int32)
    cv2.polylines(img, [pts], False, (20, 15, 10), thickness=8)
    cv2.polylines(img, [pts], False, (0, 0, 0), thickness=3)
    # Fraying around tear
    for i in range(-12, 13):
        pt = pts[1] + np.array([i, i // 2])
        cv2.circle(img, tuple(pt), 2, (60, 45, 35), -1)
    return img


def create_stained_fabric(size=256):
    """Simulate fabric with a stain defect."""
    img = create_uniform_fabric(size)
    # Oil-like stain
    center = (size // 2, size // 2 - 20)
    for r in range(50, 0, -5):
        alpha = 1 - r / 55
        color = (int(30 * alpha), int(50 * alpha), int(20 * alpha))
        cv2.ellipse(img, center, (r, int(r * 0.7)), 30, 0, 360, color, -1)
    # Blend
    img = cv2.GaussianBlur(img, (7, 7), 3)
    return img


def create_hole_fabric(size=256):
    """Simulate fabric with holes."""
    img = create_uniform_fabric(size)
    positions = [(80, 80), (160, 120), (100, 180)]
    for cx, cy in positions:
        r = np.random.randint(10, 22)
        cv2.ellipse(img, (cx, cy), (r, int(r*0.8)), np.random.randint(0,90), 0, 360, (10, 8, 6), -1)
        cv2.ellipse(img, (cx, cy), (r-3, int((r-3)*0.8)), np.random.randint(0,90), 0, 360, (0, 0, 0), -1)
    return img


if __name__ == "__main__":
    samples = [
        ("test_images/good_fabric_1.png", create_uniform_fabric()),
        ("test_images/good_fabric_2.png", create_uniform_fabric()),
        ("test_images/defect_tear.png",   create_torn_fabric()),
        ("test_images/defect_stain.png",  create_stained_fabric()),
        ("test_images/defect_hole.png",   create_hole_fabric()),
    ]

    for path, img in samples:
        cv2.imwrite(path, img)
        print(f"  Created: {path}")

    print("\n✅ Test images generated in ./test_images/")
    print("   Run: python cli.py test_images/ to batch analyze")
