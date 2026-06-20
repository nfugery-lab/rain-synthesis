import cv2
import numpy as np
import glob
import os
import random

def get_noise(img, value=10):
    noise = np.random.uniform(0, 256, img.shape[0:2])
    v = value * 0.01
    noise[np.where(noise < (256 - v))] = 0

    k = np.array([[0, 0.1, 0],
                  [0.1, 8, 0.1],
                  [0, 0.1, 0]])

    noise = cv2.filter2D(noise, -1, k)
    return noise


def rain_blur(noise, length=10, angle=0, w=1):
    # OpenCV GaussianBlur WAJIB menggunakan bilangan GANJIL dan minimal 1
    if w % 2 == 0:
        w = max(1, w + 1)

    trans = cv2.getRotationMatrix2D((length / 2, length / 2), angle - 45, 1 - length / 100.0)
    dig = np.diag(np.ones(length))  
    k = cv2.warpAffine(dig, trans, (length, length))  
    k = cv2.GaussianBlur(k, (w, w), 0) 

    blurred = cv2.filter2D(noise, -1, k) 

    cv2.normalize(blurred, blurred, 0, 255, cv2.NORM_MINMAX)
    blurred = np.array(blurred, dtype=np.uint8)
    return blurred


def process_rain_and_mist(img_path, depth_path, out_dir, noise_val, rain_len, rain_angle, rain_thickness, alpha, mist_strength):
    # 1. Load Gambar Asli
    img = cv2.imread(img_path)
    if img is None:
        print(f"Gagal membaca gambar: {img_path}")
        return

    # 2. Load Depth Map (Asumsi user: 1 = dekat, 0 = jauh)
    if os.path.exists(depth_path):
        depth = cv2.imread(depth_path, cv2.IMREAD_GRAYSCALE)
        if depth is None:
            print(f"Peringatan: Gagal membaca depth map {depth_path}. Menggunakan depth flat.")
            depth = np.ones(img.shape[0:2], dtype=np.float32) * 255
        else:
            depth = depth.astype(np.float32)
            # Ambil ukuran yang sama jika depth map berbeda dimensi dengan gambar asli
            if depth.shape[0:2] != img.shape[0:2]:
                depth = cv2.resize(depth, (img.shape[1], img.shape[0]))
    else:
        print(f"Peringatan: Depth map tidak ditemukan untuk {os.path.basename(img_path)}. Menggunakan depth flat.")
        depth = np.ones(img.shape[0:2], dtype=np.float32) * 255

    # Normalisasi depth ke rentang 0.0 - 1.0
    depth_norm = depth / 255.0

    # =========================================================================
    # TAHAP I: GENERASI RAIN STREAKS (Garis Hujan dari Paper Asli)
    # =========================================================================
    noise_img = get_noise(img, value=noise_val)
    rain_streaks = rain_blur(noise_img, length=rain_len, angle=rain_angle, w=rain_thickness)
    
    # Penerapan Alpha Blending untuk Garis Hujan (J(x) pada model Anda)
    rain_streaks_f = rain_streaks.astype(np.float32)
    img_streaks = img.copy().astype(np.float32)
    for i in range(3):
        img_streaks[:, :, i] = img_streaks[:, :, i] * (255.0 - rain_streaks_f) / 255.0 + alpha * rain_streaks_f

    # =========================================================================
    # TAHAP II: GENERASI RAIN MIST / VEIL (Kabut Hujan berbasis Depth)
    # =========================================================================
    # Mask untuk area jauh: V(x) = (1 - D(x))^2
    far_mask = (1.0 - depth_norm) ** 2
    
    # Membuat Veil Noise acak berpola kabut halus via Gaussian Blur (31, 31)
    h, w = img.shape[0:2]
    veil_noise = np.random.rand(h, w).astype(np.float32)
    veil_noise = cv2.GaussianBlur(veil_noise, (31, 31), 0)
    
    # Normalisasi noise kabut agar skalanya presisi 0.0 - 1.0
    cv2.normalize(veil_noise, veil_noise, 0, 1, cv2.NORM_MINMAX)
    
    # Gabungkan Noise dengan Mask Jarak (Sesuai rumus Anda: Rain Veil = Noise * Far Mask)
    rain_veil = veil_noise * far_mask
    rain_veil_3d = np.expand_dims(rain_veil, axis=2) # Dimensi disesuaikan untuk matriks BGR (H, W, 1)

    # Definisi Atmospheric Light (A) -> Warna abu-abu keputihan khas atmosfer hujan (0.85 * 255 = ~216)
    A = np.ones_like(img, dtype=np.float32) * 216.0

    # =========================================================================
    # TAHAP III: BLENDING AKHIR (Atmospheric Scattering Model)
    # Rumus: I(x) = J(x) * (1 - beta * V(x)) + A * (beta * V(x))
    # =========================================================================
    final_effect = img_streaks * (1.0 - mist_strength * rain_veil_3d) + A * (mist_strength * rain_veil_3d)
    
    # Batasi pixel di rentang 0-255 dan kembalikan ke format gambar resmi (uint8)
    final_img = np.clip(final_effect, 0, 255).astype(np.uint8)

    # Simpan hasil dengan nama dan ekstensi yang sama persis
    cv2.imwrite(os.path.join(out_dir, os.path.basename(img_path)), final_img)


if __name__ == '__main__':
    # =========================================================================
    # CONFIG PATH DIREKTORI KOMPUTER ANDA
    # =========================================================================
    INPUT_DIR = r"C:\Users\Gery\Documents\DeRain_Sintesis\HQ-RAIN-main\img"
    DEPTH_DIR = r"C:\Users\Gery\Documents\DeRain_Sintesis\HQ-RAIN-main\depth"
    OUTPUT_DIR = r"C:\Users\Gery\Documents\DeRain_Sintesis\HQ-RAIN-main\output"
    # =========================================================================

    # Integrasi Parameter NASA dengan Parameter Kabut (Mist Strength)
    nasa_rain_physics = {
        'light': {
            'R_range': (0.5, 2.5),       # Rain Rate (mm/jam)
            'D_range': (0.5, 0.9),       # Diameter Droplet (mm)
            'Vt_range': (2.5, 4.0),      # Kecepatan Jatuh (m/s)
            'mist_range': (0.02, 0.07)   # Kabut tipis sekali/hampir jernih di kejauhan
        },
        'medium': {
            'R_range': (2.6, 10.0),
            'D_range': (1.0, 1.9),
            'Vt_range': (4.1, 6.5),
            'mist_range': (0.12, 0.22)   # Kabut sedang mulai mengaburkan background
        },
        'heavy': {
            'R_range': (10.1, 30.0),
            'D_range': (2.0, 3.0),
            'Vt_range': (6.6, 9.0),
            'mist_range': (0.28, 0.45)   # Kabut tebal/pekat (Rain Veil Efek Badai)
        }
    }

    # Membaca seluruh file gambar di folder input
    img_list = []
    for ext in ('*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG', '*.JPEG'):
        img_list.extend(glob.glob(os.path.join(INPUT_DIR, ext)))

    print(f"Menemukan {len(img_list)} gambar di folder input untuk diproses.")

    for img_path in img_list:
        filename = os.path.basename(img_path)
        
        # Hubungkan ke depth map dengan nama file yang sama
        depth_path = os.path.join(DEPTH_DIR, filename)
        
        # Eksekusi Loop untuk memisahkan hasil ke dalam 3 folder level berbeda
        for level, physics in nasa_rain_physics.items():
            
            # Sampling Nilai Fisik NASA + Nilai Mist Kekaburan
            R = random.uniform(*physics['R_range'])
            D = random.uniform(*physics['D_range'])
            Vt = random.uniform(*physics['Vt_range'])
            mist_strength = random.uniform(*physics['mist_range'])
            
            # Rumus Konversi Parameter Fisik ke Nilai Piksel Digital
            noise_val = int(100 + (28 * R))
            rain_thickness = int(2 * (D // 1) + 1)
            rain_len = int(6.5 * Vt)
            alpha = float(0.62 + (0.012 * R))
            rain_angle = random.randint(-10, 40) 
            
            # Manajemen Otomatis Subfolder Output (/light, /medium, /heavy)
            level_out_dir = os.path.join(OUTPUT_DIR, level)
            if not os.path.exists(level_out_dir):
                os.makedirs(level_out_dir)
            
            # Jalankan kombinasi pemrosesan Hujan + Kabut berbasis Depth
            process_rain_and_mist(
                img_path=img_path, 
                depth_path=depth_path, 
                out_dir=level_out_dir, 
                noise_val=noise_val, 
                rain_len=rain_len, 
                rain_angle=rain_angle, 
                rain_thickness=rain_thickness, 
                alpha=alpha,
                mist_strength=mist_strength
            )
            
        print(f"Sukses mengonversi [Rain + Depth Mist] 3 Level untuk: {filename}")

    print("\n[FINISH] Seluruh dataset upgrade Rain-Mist Berbasis Fisika NASA & Depth selesai dibuat!")