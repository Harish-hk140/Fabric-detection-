"""
Fabric Defect Detection System
Uses image processing + ML techniques to detect defects in fabric images.
"""

import cv2
import numpy as np
from PIL import Image
import os


class FabricDefectDetector:
    def __init__(self):
        self.defect_threshold = 0.035
        self.texture_threshold = 12.0
        self.edge_threshold = 0.06

    def load_image(self, image_path):
        """Load image from file path."""
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")
        return img

    def preprocess(self, image):
        """Convert to grayscale and apply noise reduction."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        denoised = cv2.GaussianBlur(gray, (5, 5), 0)
        return gray, denoised

    def analyze_texture(self, gray):
        """Analyze fabric texture uniformity using GLCM-like stats."""
        # Local standard deviation as texture measure
        kernel = np.ones((15, 15), np.float32) / 225
        mean = cv2.filter2D(gray.astype(np.float32), -1, kernel)
        mean_sq = cv2.filter2D((gray.astype(np.float32)) ** 2, -1, kernel)
        variance = mean_sq - mean ** 2
        local_std = np.sqrt(np.maximum(variance, 0))

        # Coefficient of variation
        cv_map = local_std / (mean + 1e-5)

        texture_score = float(np.std(local_std))
        return local_std, cv_map, texture_score

    def detect_edges_anomalies(self, denoised):
        """Detect edge-based anomalies indicating tears or holes."""
        edges = cv2.Canny(denoised, 50, 150)
        edge_ratio = np.sum(edges > 0) / edges.size
        return edges, edge_ratio

    def detect_color_anomalies(self, image):
        """Detect stains and color inconsistencies."""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)

        # Saturation anomalies → stains
        s_mean, s_std = np.mean(s), np.std(s)
        stain_mask = np.abs(s.astype(np.float32) - s_mean) > (2.5 * s_std)

        # Value anomalies → holes or bright spots
        v_mean, v_std = np.mean(v), np.std(v)
        brightness_mask = np.abs(v.astype(np.float32) - v_mean) > (2.5 * v_std)

        combined = stain_mask | brightness_mask
        anomaly_ratio = np.sum(combined) / combined.size
        return combined.astype(np.uint8) * 255, float(anomaly_ratio)

    def detect_pattern_breaks(self, gray):
        """Detect breaks in fabric weave pattern using FFT."""
        f = np.fft.fft2(gray.astype(np.float32))
        fshift = np.fft.fftshift(f)
        magnitude = 20 * np.log(np.abs(fshift) + 1)

        # Normalize
        magnitude_norm = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        # Check frequency distribution uniformity
        rows, cols = gray.shape
        crow, ccol = rows // 2, cols // 2
        mask = np.zeros_like(magnitude)
        cv2.circle(mask, (ccol, crow), min(rows, cols) // 8, 1, -1)

        center_energy = np.sum(magnitude * mask)
        total_energy = np.sum(magnitude) + 1e-5
        pattern_score = center_energy / total_energy

        return magnitude_norm, float(pattern_score)

    def compute_defect_map(self, image):
        """Combine all analyses into a single defect probability map."""
        gray, denoised = self.preprocess(image)
        local_std, cv_map, texture_score = self.analyze_texture(gray)
        edges, edge_ratio = self.detect_edges_anomalies(denoised)
        color_mask, color_ratio = self.detect_color_anomalies(image)
        fft_img, pattern_score = self.detect_pattern_breaks(gray)

        # Normalize maps
        std_norm = cv2.normalize(local_std, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        cv_norm = cv2.normalize(cv_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        # Weighted defect map
        defect_map = (
            0.35 * std_norm.astype(np.float32) +
            0.25 * cv_norm.astype(np.float32) +
            0.25 * color_mask.astype(np.float32) +
            0.15 * edges.astype(np.float32)
        )
        defect_map = cv2.normalize(defect_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        return defect_map, {
            "texture_score": texture_score,
            "edge_ratio": edge_ratio,
            "color_anomaly_ratio": color_ratio,
            "pattern_score": pattern_score
        }

    def classify(self, metrics):
        """Classify fabric based on computed metrics."""
        score = 0.0
        reasons = []

        # Texture uniformity check
        if metrics["texture_score"] > self.texture_threshold:
            score += 0.35
            reasons.append(f"Texture irregularity detected (score: {metrics['texture_score']:.1f})")

        # Edge anomaly check
        if metrics["edge_ratio"] > self.edge_threshold:
            score += 0.30
            reasons.append(f"Edge/tear anomaly detected (ratio: {metrics['edge_ratio']:.3f})")

        # Color anomaly check
        if metrics["color_anomaly_ratio"] > self.defect_threshold:
            score += 0.25
            reasons.append(f"Color/stain anomaly detected (ratio: {metrics['color_anomaly_ratio']:.3f})")

        # Pattern disruption
        if metrics["pattern_score"] < 0.15:
            score += 0.10
            reasons.append(f"Weave pattern disruption detected")

        confidence = min(score * 100, 99.9)
        is_defective = score >= 0.30

        return {
            "is_defective": is_defective,
            "confidence": round(confidence, 1),
            "label": "DEFECTIVE" if is_defective else "NON-DEFECTIVE",
            "defect_score": round(score, 3),
            "reasons": reasons if is_defective else ["No significant defects found"],
            "metrics": metrics
        }

    def analyze(self, image_path):
        """Full pipeline: load → process → classify → return results."""
        image = self.load_image(image_path)
        defect_map, metrics = self.compute_defect_map(image)
        result = self.classify(metrics)
        result["defect_map"] = defect_map
        result["original"] = image
        result["image_path"] = image_path
        result["image_size"] = f"{image.shape[1]}x{image.shape[0]}"
        return result


if __name__ == "__main__":
    import sys
    detector = FabricDefectDetector()
    path = sys.argv[1] if len(sys.argv) > 1 else "sample_fabric.jpg"
    result = detector.analyze(path)
    print(f"\n{'='*50}")
    print(f"  FABRIC DEFECT DETECTION RESULT")
    print(f"{'='*50}")
    print(f"  Status     : {result['label']}")
    print(f"  Confidence : {result['confidence']}%")
    print(f"  Reasons    :")
    for r in result["reasons"]:
        print(f"    - {r}")
    print(f"{'='*50}\n")
