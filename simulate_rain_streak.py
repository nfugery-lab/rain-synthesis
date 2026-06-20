import os
import cv2
import numpy as np

from rain_streak import RainStreakSynthesizer


# ==================================================
# INPUT PATH
# ==================================================

raw_folder = r"C:\Users\nfu11\OneDrive\Documents\FILE Github GERY\img"

output_folder = r"C:\Users\nfu11\OneDrive\Documents\FILE Github GERY"


# ==================================================
# CREATE OUTPUT FOLDERS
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

synth = RainStreakSynthesizer()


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

    img_path = os.path.join(
        raw_folder,
        name
    )

    img = cv2.imread(img_path)

    if img is None:
        print("Cannot read image.")
        continue

    img = img.astype(np.float32) / 255.0


    # ==========================================
    # GENERATE HEAVY RAIN
    # ==========================================

    heavy_rain = synth.generate_heavy_rain(
        img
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
        os.path.join(
            light_dir,
            base_name + ".png"
        ),
        (light_rain * 255).astype(np.uint8)
    )

    cv2.imwrite(
        os.path.join(
            medium_dir,
            base_name + ".png"
        ),
        (medium_rain * 255).astype(np.uint8)
    )

    cv2.imwrite(
        os.path.join(
            heavy_dir,
            base_name + ".png"
        ),
        (heavy_rain * 255).astype(np.uint8)
    )


print()
print("===================================")
print("Pure rain streak generation finished.")
print("===================================")