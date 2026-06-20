import os
import cv2
import numpy as np

from rain_synthesis import RainSynthesizer


# ==================================================
# INPUT PATH
# ==================================================

raw_folder = r"C:\Users\Gery\Documents\mAP_coco\synthesis_COCO\coco_outdoor"

depth_folder = r"C:\Users\Gery\Documents\mAP_coco\synthesis_COCO\depth"

output_folder = r"C:\Users\Gery\Documents\mAP_coco\synthesis_COCO\coco_rainy"


# ==================================================
# CREATE OUTPUT FOLDER
# ==================================================

light_dir = os.path.join(output_folder, "light")
medium_dir = os.path.join(output_folder, "medium")
heavy_dir = os.path.join(output_folder, "heavy")

os.makedirs(light_dir, exist_ok=True)
os.makedirs(medium_dir, exist_ok=True)
os.makedirs(heavy_dir, exist_ok=True)


# ==================================================
# INITIALIZE SYNTHESIZER
# ==================================================

synth = RainSynthesizer()


# ==================================================
# IMAGE LIST
# ==================================================

files = sorted(os.listdir(raw_folder))

print("Total images:", len(files))


# ==================================================
# MAIN LOOP
# ==================================================

for idx, name in enumerate(files):

    if not (
            name.endswith(".jpg")
            or name.endswith(".png")
    ):
        continue

    print(f"[{idx+1}/{len(files)}] {name}")

    base_name = os.path.splitext(name)[0]

    # ==========================================
    # LOAD IMAGE
    # ==========================================

    img_path = os.path.join(raw_folder, name)

    img = cv2.imread(img_path)

    if img is None:
        print("Cannot read image.")
        continue

    img = img.astype(np.float32) / 255.0


    # ==========================================
    # LOAD DEPTH MAP
    # ==========================================

    depth_path = os.path.join(
        depth_folder,
        base_name + "_depth.png"
    )

    if os.path.exists(depth_path):

        depth = cv2.imread(
            depth_path,
            cv2.IMREAD_GRAYSCALE
        )

        depth = depth.astype(np.float32) / 255.0

    else:

        print("Depth not found.")

        depth = np.ones(
            img.shape[:2],
            dtype=np.float32
        )


    # ==========================================
    # GENERATE HEAVY RAIN
    # ==========================================

    heavy_rain = synth.generate_heavy_rain(
        img,
        depth
    )


    # ==========================================
    # GENERATE LIGHT RAIN
    # ==========================================

    light_rain = synth.generate_light_rain(
        img,
        heavy_rain
    )


    # ==========================================
    # GENERATE MEDIUM RAIN
    # ==========================================

    medium_rain = synth.generate_medium_rain(
        img,
        heavy_rain
    )


    # ==========================================
    # SAVE RESULTS
    # ==========================================

    cv2.imwrite(
        os.path.join(light_dir, base_name + ".png"),
        (light_rain * 255).astype(np.uint8)
    )

    cv2.imwrite(
        os.path.join(medium_dir, base_name + ".png"),
        (medium_rain * 255).astype(np.uint8)
    )

    cv2.imwrite(
        os.path.join(heavy_dir, base_name + ".png"),
        (heavy_rain * 255).astype(np.uint8)
    )


print()
print("===================================")
print("Synthetic rain generation finished.")
print("===================================")