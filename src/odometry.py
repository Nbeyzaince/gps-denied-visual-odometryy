import numpy as np

class VisualOdometry2D:
    """
    Kareler arasi yer degistirme vektorlerini entegre ederek GPS sinyali olmadan
    IHA'nin 2D uzaydaki konumunu, hizini ve rotasini hesaplar.
    """
    def __init__(self, start_x=0.0, start_y=0.0, pixel_to_meter=0.25):
        self.x = start_x
        self.y = start_y
        self.pixel_to_meter = pixel_to_meter  # 1 pikselin arazideki gercek metre karsiligi
        self.trajectory = [(start_x, start_y)]
        self.total_distance_m = 0.0
        self.current_speed_ms = 0.0
        self.heading_deg = 0.0

    def update(self, dx_px, dy_px, fps=30.0):
        """
        Girdi: Piksel cinsinden yer degistirme (dx, dy)
        Cikti: Guncel konum (x, y)
        """
        # Ani sicramalari onlemek icin hiz limiti (hatali okuma korumasi)
        step_px = np.hypot(dx_px, dy_px)
        if step_px > 60.0:
            return self.x, self.y

        # Yeni konumu onceki konumun uzerine ekle
        self.x += dx_px
        self.y += dy_px
        self.trajectory.append((self.x, self.y))

        # Metrik hiz ve toplam mesafe hesaplamalari
        step_meters = step_px * self.pixel_to_meter
        self.total_distance_m += step_meters
        self.current_speed_ms = step_meters * fps

        # IHA'nin yon acisini (Heading) derece cinsinden hesapla
        if step_px > 0.5:
            self.heading_deg = float(np.degrees(np.arctan2(dy_px, dx_px)))

        return self.x, self.y