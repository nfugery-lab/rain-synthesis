import os
import re
import json
import glob
import numpy as np
import cv2

class RainSimulation:
    def __init__(self, params: dict, image_path: str, intrinsic_data: dict = None):
        """
        Inisialisasi simulasi refraksi fisik tetesan air hujan pada kaca depan.
        """
        self.M = float(params.get("M", 200.0))
        self.B = float(params.get("B", 6000.0))
        self.psi = float(params.get("psi", 35.0)) * np.pi / 180.0
        
        self.n_water = 1.33
        self.n_air = 1.0
        self.gamma = np.arcsin(self.n_air / self.n_water)  # Sudut kritis TIR
        
        self.image = cv2.imread(image_path)
        if self.image is None:
            raise FileNotFoundError(f"Citra masukan tidak ditemukan: {image_path}")
            
        self.h, self.w = self.image.shape[:2]
        
        # Penentuan matriks intrinsik kamera
        self.intrinsic = np.zeros((3, 3), dtype=np.float64)
        if intrinsic_data:
            self.intrinsic[0, 0] = float(intrinsic_data.get("fx", 1150.0))
            self.intrinsic[1, 1] = float(intrinsic_data.get("fy", 1150.0))
            self.intrinsic[2, 2] = 1.0
            self.intrinsic[0, 2] = float(intrinsic_data.get("u0", self.w / 2.0))
            self.intrinsic[1, 2] = float(intrinsic_data.get("v0", self.h / 2.0))
        else:
            # Standar default fokal kamera
            self.intrinsic[0, 0] = 1150.0
            self.intrinsic[1, 1] = 1150.0
            self.intrinsic[2, 2] = 1.0
            self.intrinsic[0, 2] = self.w / 2.0
            self.intrinsic[1, 2] = self.h / 2.0
            
        # Vektor normal bidang kaca depan (nW)
        self.normal = np.array([0.0, -1.0 * np.cos(self.psi), np.sin(self.psi)], dtype=np.float64)
        
        # Proyeksi pusat optik ke bidang kaca depan (o_g)
        self.o_g = (self.normal[2] * self.M / np.dot(self.normal, self.normal)) * self.normal
        
        self.centers = []
        self.radius = []
        self.g_centers = []
        self.g_radius = []
        
        self.rain_image = None
        self.mask = None
        self.blur_image = None

    def to_glass(self, x: float, y: float) -> np.ndarray:
        """Memproyeksikan koordinat piksel 2D ke koordinat 3D pada bidang kaca depan."""
        w = self.M * np.tan(self.psi) / (np.tan(self.psi) - (y - self.intrinsic[1, 2]) / self.intrinsic[1, 1])
        u = w * (x - self.intrinsic[0, 2]) / self.intrinsic[0, 0]
        v = w * (y - self.intrinsic[1, 2]) / self.intrinsic[1, 1]
        return np.array([u, v, w], dtype=np.float64)

    def w_in_plane(self, u: float, v: float) -> float:
        """Menghitung nilai w koordinat kedalaman pada bidang kaca depan."""
        return (self.normal[2] * self.M - self.normal[0] * u - self.normal[1] * v) / self.normal[2]

    def get_sphere_raindrops(self, W: int, H: int):
        """Menghasilkan koordinat sebaran sferis droplet air pada kaca depan."""
        self.g_centers.clear()
        self.g_radius.clear()
        self.centers.clear()
        self.radius.clear()
        
        left_upper = self.to_glass(0, 0)
        left_bottom = self.to_glass(0, H)
        right_bottom = self.to_glass(W, H)
        
        # Jumlah droplet acak dari distribusi seragam (100 s.d 200)
        n_droplets = np.random.randint(100, 201)
        
        for _ in range(n_droplets):
            u = left_bottom[0] + (right_bottom[0] - left_bottom[0]) * np.random.rand()
            v = left_upper[1] + (right_bottom[1] - left_upper[1]) * np.random.rand()
            w = self.w_in_plane(u, v)
            
            # Sudut kontak tau antara 30 s.d 45 derajat
            tau = np.random.randint(30, 46) * np.pi / 180.0
            
            # Radius pada bidang kaca (0.8 s.d 1.4 mm)
            glass_r = 0.8 + 0.6 * np.random.rand()
            r_sphere = glass_r / np.sin(tau)
            
            g_c = np.array([u, v, w], dtype=np.float64)
            c = g_c - self.normal * r_sphere * np.cos(tau)
            
            self.g_centers.append(g_c)
            self.g_radius.append(glass_r)
            self.centers.append(c)
            self.radius.append(r_sphere)

    def in_sphere_raindrop(self, x: int, y: int) -> int:
        """Mengecek indeks droplet apabila koordinat piksel (x, y) berada di dalamnya."""
        p = self.to_glass(x, y)
        for i, g_c in enumerate(self.g_centers):
            if np.linalg.norm(p - g_c) <= self.g_radius[i]:
                return i
        return -1

    def to_sphere_section_env(self, x: int, y: int, idx: int) -> np.ndarray:
        """Melacak jalur refraksi fisis cahaya luar menembus droplet air."""
        center = self.centers[idx]
        r_sphere = self.radius[idx]
        p_g = self.to_glass(x, y)
        
        norm_pg = np.linalg.norm(p_g)
        alpha = np.arccos(np.dot(p_g, self.normal) / norm_pg)
        beta = np.arcsin(self.n_air * np.sin(alpha) / self.n_water)
        
        po = p_g - self.o_g
        norm_po = np.linalg.norm(po)
        if norm_po > 0:
            po = po / norm_po
            
        i_1 = self.normal + np.tan(beta) * po
        i_1 = i_1 / np.linalg.norm(i_1)
        
        oc = p_g - center
        tmp = np.dot(i_1, oc)
        
        discriminant = tmp**2 - np.dot(oc, oc) + r_sphere**2
        if discriminant < 0:
            raise ValueError("TIR (Total Internal Reflection)")
            
        d = -tmp + np.sqrt(discriminant)
        p_w = p_g + d * i_1
        
        normal_w = p_w - center
        normal_w = normal_w / np.linalg.norm(normal_w)
        
        d_proj = (np.dot(p_w, normal_w) - np.dot(normal_w, p_g)) / np.dot(normal_w, normal_w)
        p_a = p_w - (d_proj * normal_w + p_g)
        norm_pa = np.linalg.norm(p_a)
        if norm_pa > 0:
            p_a = p_a / norm_pa
            
        norm_pw_pg = np.linalg.norm(p_w - p_g)
        if norm_pw_pg > 0:
            eta = np.arccos(np.dot(normal_w, p_w - p_g) / norm_pw_pg)
        else:
            eta = 0.0
            
        if eta >= self.gamma:
            raise ValueError("TIR")
            
        theta = np.arcsin(self.n_water * np.sin(eta) / self.n_air)
        i_2 = normal_w + np.tan(theta) * p_a
        
        p_e = p_w + ((self.B - p_w[2]) / i_2[2]) * i_2
        p_i = np.dot(self.intrinsic, p_e) / self.B
        return np.round(p_i[:2]).astype(int)

    def render(self):
        """Merender gambar simulasi dengan memetakan piksel refraksi fisis."""
        self.rain_image = self.image.copy()
        self.mask = np.zeros((self.h, self.w), dtype=np.uint8)
        
        self.get_sphere_raindrops(self.w, self.h)
        
        for x in range(self.w):
            for y in range(self.h):
                idx = self.in_sphere_raindrop(x, y)
                if idx != -1:
                    try:
                        p_env = self.to_sphere_section_env(x, y, idx)
                        u_env, v_env = p_env[0], p_env[1]
                        
                        # Pastikan koordinat hasil refraksi berada di dalam dimensi gambar
                        u_env = np.clip(u_env, 0, self.w - 1)
                        v_env = np.clip(v_env, 0, self.h - 1)
                        
                        self.rain_image[y, x] = self.image[v_env, u_env]
                        self.mask[y, x] = 255
                    except ValueError:
                        # Atur piksel menjadi hitam bila terjadi pemantulan internal sempurna (TIR)
                        self.rain_image[y, x] = [0, 0, 0]
                        self.mask[y, x] = 255

    @staticmethod
    def get_blur_kernel(diameter: int) -> np.ndarray:
        """Membuat matriks konvolusi piringan melingkar fisis (disc kernel)."""
        kernel = np.zeros((diameter, diameter), dtype=np.float32)
        radius = diameter / 2.0
        count = 0
        for i in range(diameter):
            for j in range(diameter):
                if (i - radius)**2 + (j - radius)**2 < radius**2:
                    kernel[i, j] = 1.0
                    count += 1
        if count > 0:
            kernel /= count
        return kernel

    def apply_blur(self, diameter: int):
        """Menerapkan efek out-of-focus blur parsial menggunakan masker biner."""
        if self.rain_image is None:
            raise ValueError("Lakukan proses render() terlebih dahulu.")
            
        kernel = self.get_blur_kernel(diameter)
        blurred = cv2.filter2D(self.rain_image, -1, kernel)
        
        # Tingkatkan eksposur kontras pada area basah (ref: blured * 1.2)
        blurred = np.clip(blurred * 1.2, 0, 255).astype(np.uint8)
        
        self.blur_image = self.image.copy()
        # Salin area buram hanya pada koordinat piksel tetesan air hujan
        np.copyto(self.blur_image, blurred, where=(self.mask[:, :, None] == 255))


def compute_edge_map(img: np.ndarray) -> np.ndarray:
    """
    Deteksi batas tepi kustom Laplacian teroptimasi (Vektorisasi edge.cpp).
    """
    h, w, c = img.shape
    edge = np.zeros((h, w), dtype=np.float32)
    img_f = img.astype(np.float32)
    
    # Selisih Atas
    diff_up = np.abs(img_f[1:, :] - img_f[:-1, :])
    edge[1:, :] += np.sum(diff_up, axis=2)
    
    # Selisih Bawah
    diff_down = np.abs(img_f[:-1, :] - img_f[1:, :])
    edge[:-1, :] += np.sum(diff_down, axis=2)
    
    # Selisih Kiri
    diff_left = np.abs(img_f[:, 1:] - img_f[:, :-1])
    edge[:, 1:] += np.sum(diff_left, axis=2)
    
    # Selisih Kanan
    diff_right = np.abs(img_f[:, :-1] - img_f[:, 1:])
    edge[:, :-1] += np.sum(diff_right, axis=2)
    
    return (edge / 4.0).astype(np.uint8)


# =====================================================================
# INTEGRASI PIPELINE DATASET (REPLIKASI SEPENUHNYA DARI main.cpp)
# =====================================================================
def run_dataset_pipeline(image_dir: str, save_dir: str, config_params: dict):
    """
    Fungsi replikasi alur kerja main.cpp untuk menghasilkan data sintetis segmentasi semantik.
    """
    image_paths = glob.glob(os.path.join(image_dir, "leftImage/train/*/*.png"), recursive=True)
    if not image_paths:
        print("Peringatan: Tidak ditemukan citra Cityscapes pada struktur direktori tersebut.")
        return
        
    os.makedirs(save_dir, exist_ok=True)
    print(f"Total citra yang ditemukan: {len(image_paths)}")
    
    # Inisialisasi generator nomor acak
    np.random.seed(42)
    
    for idx, img_path in enumerate(image_paths):
        if idx % 10 == 0:
            print(f"Memproses: {idx} / {len(image_paths)}")
            
        # Tentukan parameter fisis acak per citra
        params = {
            "M": np.random.randint(100, 501),
            "B": np.random.randint(4000, 8001),
            "psi": np.random.randint(30, 46)
        }
        
        try:
            # Memuat data intrinsik dari file JSON eksternal jika ada
            json_path = img_path.replace("leftImage", "camera").replace("leftImg8bit.png", "camera.json")
            intrinsic_dict = None
            if os.path.exists(json_path):
                with open(json_path, 'r') as f:
                    js_data = json.load(f)
                intrinsic_dict = js_data.get("intrinsic", None)
                
            sim = RainSimulation(params, img_path, intrinsic_dict)
            
            # Ubah skala citra asli ke 0.25
            img_resized = cv2.resize(sim.image, (0, 0), fx=0.25, fy=0.25)
            cv2.imwrite(os.path.join(save_dir, f"{idx}_I.png"), img_resized)
            
            # Menghasilkan 3 variasi render per gambar asli
            for count in range(3):
                sim.render()
                
                # Tentukan ukuran kernel buram acak (antara diameter 3 s.d 20 piksel)
                blur_dia = np.random.randint(3, 21)
                sim.apply_blur(blur_dia)
                
                # Resizing citra luaran dengan interpolasi normal bilinear
                mask_res = cv2.resize(sim.mask, (0, 0), fx=0.25, fy=0.25, interpolation=cv2.INTER_NEAREST)
                blur_res = cv2.resize(sim.blur_image, (0, 0), fx=0.25, fy=0.25)
                
                cv2.imwrite(os.path.join(save_dir, f"{idx}_{count}_M.png"), mask_res)
                cv2.imwrite(os.path.join(save_dir, f"{idx}_{count}_B.png"), blur_res)
                
                # --- Pemrosesan Anotasi Segmentasi Semantik & Instance ---
                path_sem = img_path.replace("leftImage", "gtFine")
                path_sem_seg = path_sem.replace("leftImg8bit.png", "gtFine_labelIds.png")
                path_ins_seg = path_sem.replace("leftImg8bit.png", "gtFine_instanceIds.png")
                path_sem_color = path_sem.replace("leftImg8bit.png", "gtFine_color.png")
                
                if os.path.exists(path_sem_seg):
                    sem_img = cv2.imread(path_sem_seg, cv2.IMREAD_UNCHANGED)
                    # WAJIB INTER_NEAREST untuk menjaga konsistensi ID kelas diskret semantik
                    sem_res = cv2.resize(sem_img, (0, 0), fx=0.25, fy=0.25, interpolation=cv2.INTER_NEAREST)
                    cv2.imwrite(os.path.join(save_dir, f"{idx}_{count}_S.png"), sem_res)
                    
                if os.path.exists(path_sem_color):
                    sem_col = cv2.imread(path_sem_color)
                    sem_col_res = cv2.resize(sem_col, (0, 0), fx=0.25, fy=0.25, interpolation=cv2.INTER_NEAREST)
                    cv2.imwrite(os.path.join(save_dir, f"{idx}_{count}_S_color.png"), sem_col_res)
                    
                if os.path.exists(path_ins_seg):
                    ins_img = cv2.imread(path_ins_seg, cv2.IMREAD_UNCHANGED)
                    # WAJIB INTER_NEAREST untuk menjaga ID instance unik
                    ins_res = cv2.resize(ins_img, (0, 0), fx=0.25, fy=0.25, interpolation=cv2.INTER_NEAREST)
                    cv2.imwrite(os.path.join(save_dir, f"{idx}_{count}_Ins.png"), ins_res)
                    
        except Exception as err:
            print(f"Error memproses file {img_path}: {err}")