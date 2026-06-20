import cv2
import numpy as np


class RainStreakSynthesizer:

    def __init__(self):

        # ==========================================
        # Rain parameters
        # ==========================================
        self.rain_density = 0.003

        # Motion blur
        self.streak_angle = -70
        self.streak_min_len = 30
        self.streak_max_len = 50

        # Brightness and contrast
        self.streak_brightness = 1.8
        self.contrast_boost = 2.5

        # Alpha for level generation
        self.alpha_light = 0.30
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
    def generate_heavy_rain(self, img):

        h, w = img.shape[:2]

        # ======================================
        # Random impulse image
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
        # Sharpen
        # ======================================
        rain_streaks = self.sharpen(rain_streaks)

        # ======================================
        # Contrast enhancement
        # ======================================
        rain_streaks *= self.contrast_boost

        rain_streaks = np.clip(
            rain_streaks,
            0,
            1
        )

        # ======================================
        # RGB rain layer
        # ======================================
        rain_rgb = cv2.merge([
            rain_streaks,
            rain_streaks,
            rain_streaks
        ])

        rain_rgb *= self.streak_brightness

        rain_rgb = np.clip(
            rain_rgb,
            0,
            1
        )

        # ======================================
        # Additive blending
        # I_H = I + R
        # ======================================
        heavy_rain = img + rain_rgb

        heavy_rain = np.clip(
            heavy_rain,
            0,
            1
        )

        return heavy_rain

    # ==========================================
    # Generic alpha blending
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
    # Light rain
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

    # ==========================================
    # Medium rain
    # ==========================================
    def generate_medium_rain(
            self,
            img,
            heavy_rain):

        return self.generate_level_rain(
            img,
            heavy_rain,
            self.alpha_medium
        )

    # ==========================================
    # Heavy rain
    # ==========================================
    def generate_heavy_level(
            self,
            heavy_rain):

        return heavy_rain