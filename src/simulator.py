import cv2
import numpy as np

class AerialSimulator:
    """
    GPS sinyali kesildiginde (GPS-Denied) algoritmayi test etmek icin
    yapay bir arazi haritasi uzerinde ucan IHA kamerasini simule eder.
    """
    def __init__(self, map_size=2000, frame_size=(640, 480)):
        self.map_size = map_size          # Haritanin genislik ve yuksekligi (2000x2000 piksel)
        self.fw, self.fh = frame_size     # Kameranin tek seferde gordugu pencere boyutu (640x480)
        self.ground_map = self._generate_terrain_map()
        self.step = 0                     # Ucus adimi sayaci
        self.true_positions = []          # IHA'nin gercek koordinatlarini tutan liste

    def _generate_terrain_map(self):
        # 1. Zemin dokusu olusturma (Toprak/arazi tonlarinda rastgele pikseller)
        rng = np.random.default_rng(42)
        terrain = rng.integers(75, 115, (self.map_size, self.map_size, 3), dtype=np.uint8)
        terrain = cv2.GaussianBlur(terrain, (7, 7), 0)

        # 2. Yere yollar ve pist cizgileri cizme (Algoritmanin kolayca kose yakalamasi icin)
        cv2.line(terrain, (200, 0), (200, self.map_size), (160, 160, 160), 18)
        cv2.line(terrain, (0, 1000), (self.map_size, 1000), (150, 150, 150), 22)
        cv2.line(terrain, (400, 300), (1700, 1600), (140, 140, 140), 14)

        # 3. Haritaya 180 adet bina, hangar ve kaya blogu ekleme
        for _ in range(180):
            x = int(rng.integers(100, self.map_size - 150))
            y = int(rng.integers(100, self.map_size - 150))
            w = int(rng.integers(25, 85))
            h = int(rng.integers(25, 85))
            color = (int(rng.integers(40, 210)), int(rng.integers(40, 210)), int(rng.integers(40, 210)))
            cv2.rectangle(terrain, (x, y), (x + w, y + h), color, -1)
            cv2.rectangle(terrain, (x, y), (x + w, y + h), (30, 30, 30), 2)

        return terrain

    def get_next_frame(self):
        """Her cagrildiginda IHA'yi bir adim ilerletir ve o anki kamera goruntusunu verir."""
        if self.step > 260:  # 260 adim sonunda ucus tamamlanir
            return None, None

        # IHA'nin harita uzerindeki gercek S-manevrasi rotasi
        cx = int(450 + self.step * 4.2)
        cy = int(1000 + np.sin(self.step * 0.04) * 260 - self.step * 1.1)

        # Kameranin gordugu 640x480'lik bolgeyi buyuk haritadan kesip al
        x1 = cx - self.fw // 2
        y1 = cy - self.fh // 2
        frame = self.ground_map[y1:y1 + self.fh, x1:x1 + self.fw].copy()

        # Gercekci kamera sensor gurultusu (parazit) ekleme
        noise = np.random.normal(0, 4, frame.shape).astype(np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        self.true_positions.append((cx, cy))
        self.step += 1
        return frame, (cx, cy)