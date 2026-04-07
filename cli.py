"""
CLI Tool for Fabric Defect Detection
Usage:
  python cli.py image.jpg
  python cli.py folder_of_images/
  python cli.py image.jpg --save-map
"""

import sys
import os
import argparse
import cv2
from detector import FabricDefectDetector


def print_banner():
    print("""
╔══════════════════════════════════════════╗
║    🔬 FABRIC DEFECT DETECTION SYSTEM     ║
╚══════════════════════════════════════════╝
""")


def analyze_single(detector, path, save_map=False):
    print(f"  Analyzing: {os.path.basename(path)}")
    result = detector.analyze(path)

    status_sym = "❌ DEFECTIVE" if result["is_defective"] else "✅ GOOD"
    print(f"  Result   : {status_sym}")
    print(f"  Confidence: {result['confidence']}%")
    print(f"  Size     : {result['image_size']}")
    print()
    print("  Detection Log:")
    for r in result["reasons"]:
        print(f"    → {r}")

    print()
    print("  Raw Metrics:")
    for k, v in result["metrics"].items():
        print(f"    {k:<28} {v:.4f}")

    if save_map:
        map_path = path.rsplit(".", 1)[0] + "_defect_map.png"
        import cv2
        colored = cv2.applyColorMap(result["defect_map"], cv2.COLORMAP_JET)
        cv2.imwrite(map_path, colored)
        print(f"\n  Defect map saved: {map_path}")

    return result


def analyze_folder(detector, folder, save_map=False):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
    images = [f for f in os.listdir(folder) if os.path.splitext(f)[1].lower() in exts]

    if not images:
        print(f"No images found in {folder}")
        return

    print(f"Found {len(images)} images\n")
    defective, good = 0, 0

    for img_file in images:
        path = os.path.join(folder, img_file)
        print("─" * 50)
        result = analyze_single(detector, path, save_map)
        if result["is_defective"]:
            defective += 1
        else:
            good += 1

    print("═" * 50)
    print(f"  SUMMARY: {len(images)} images analyzed")
    print(f"  ✅ Good     : {good}")
    print(f"  ❌ Defective: {defective}")
    print("═" * 50)


def main():
    parser = argparse.ArgumentParser(description="Fabric Defect Detection CLI")
    parser.add_argument("path", help="Image file or folder path")
    parser.add_argument("--save-map", action="store_true", help="Save defect heatmap")
    args = parser.parse_args()

    print_banner()
    detector = FabricDefectDetector()

    if os.path.isdir(args.path):
        analyze_folder(detector, args.path, args.save_map)
    elif os.path.isfile(args.path):
        print("─" * 50)
        analyze_single(detector, args.path, args.save_map)
        print("─" * 50)
    else:
        print(f"Error: '{args.path}' not found.")
        sys.exit(1)


if __name__ == "__main__":
    main()
