import cv2
import numpy as np


class RainSynthesizer:

    def __init__(self):

        # ==========================================
        # Rain Parameters
        # ==========================================
        self.rain_density = 0.006

        # Motion blur
        self.streak_angle = -70
        self.streak_min_len = 25
        self.streak_max_len = 40

        # Rain enhancement
        self.contrast_boost = 2.2

        # Depth modulation
        self.depth_exp = 1.8

        self.near_weight = 4.0
        self.mid_weight = 2.5
        self.far_weight = 1.2

        # Intensity level alpha
        self.alpha_light = 0.35
        self.alpha_medium = 0.60
        self.alpha_heavy = 1.00

    # ==========================================
    # Sharpen filter
    # ==========================================
    def sharpen(self, img):

        kernel = np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0]
        ])

        return cv2.filter2D(img, -1, kernel)

    # ==========================================
    # Heavy rain generation
    # ==========================================
    def generate_heavy_rain(self, img, depth):

        h, w = img.shape[:2]

        # ======================================
        # Random impulse generation
        # ======================================
        rain_layer = np.zeros((h, w), dtype=np.float32)

        num_drops = int(self.rain_density * h * w)

        ys = np.random.randint(0, h, num_drops)
        xs = np.random.randint(0, w, num_drops)

        rain_layer[ys, xs] = 1.0

        # ======================================
        # Motion blur kernel
        # ======================================
        length = np.random.randint(
            self.streak_min_len,
            self.streak_max_len
        )

        kernel = np.zeros((length, length), dtype=np.float32)

        cv2.line(
            kernel,
            (length // 2, 0),
            (length // 2, length - 1),
            1,
            1
        )

        M = cv2.getRotationMatrix2D(
            (length / 2, length / 2),
            self.streak_angle,
            1
        )

        kernel = cv2.warpAffine(
            kernel,
            M,
            (length, length)
        )

        kernel /= kernel.sum()

        rain_streaks = cv2.filter2D(
            rain_layer,
            -1,
            kernel
        )

        # ======================================
        # Sharpen and contrast
        # ======================================
        rain_streaks = self.sharpen(rain_streaks)

        rain_streaks *= self.contrast_boost

        rain_streaks = np.clip(
            rain_streaks,
            0,
            1
        )

        # ======================================
        # Depth masks
        # ======================================
        near_mask = depth ** self.depth_exp

        mid_mask = 1 - np.abs(depth - 0.5) * 2
        mid_mask = np.clip(mid_mask, 0, 1)

        far_mask = (1 - depth) ** 2

        # ======================================
        # Multi-layer rain
        # ======================================
        rain_combined = (
            rain_streaks * near_mask * self.near_weight +
            rain_streaks * mid_mask * self.mid_weight +
            rain_streaks * far_mask * self.far_weight
        )

        rain_combined = np.clip(
            rain_combined,
            0,
            1
        )

        # ======================================
        # RGB rain layer
        # ======================================
        rain_rgb = cv2.merge([
            rain_combined,
            rain_combined,
            rain_combined
        ])

        # ======================================
        # Screen blending
        # I_H = 1-(1-I)(1-R)
        # ======================================
        heavy_rain = 1 - (1 - img) * (1 - rain_rgb)

        heavy_rain = np.clip(
            heavy_rain,
            0,
            1
        )

        return heavy_rain

    # ==========================================
    # Generate light / medium rain
    # I_r=(1-a)I+aI_H
    # ==========================================
    def generate_level_rain(
            self,
            img,
            heavy_rain,
            alpha):

        out = (
            (1 - alpha) * img +
            alpha * heavy_rain
        )

        out = np.clip(
            out,
            0,
            1
        )

        return out

    # ==========================================
    # Helper functions
    # ==========================================
    def generate_light_rain(
            self,
            img,
            heavy_rain):

        return self.generate_level_rain(
            img,
            heavy_rain,
            self.alpha_light
        )

    def generate_medium_rain(
            self,
            img,
            heavy_rain):

        return self.generate_level_rain(
            img,
            heavy_rain,
            self.alpha_medium
        )

    def generate_heavy_level(
            self,
            heavy_rain):

        return heavy_rain