import cv2
import numpy as np

class VisualMotionEstimator:
    """
    Ardisik iki kamera karesi arasindaki yer sekillerini (ORB) bulur,
    RANSAC ile hatali eslesmeleri eler ve kameranin hareket vektorunu hesaplar.
    """
    def __init__(self, max_features=800):
        # ORB: Hizli ve donmeye karsi dayanikli anahtar nokta (keypoint) cikarici
        self.orb = cv2.ORB_create(nfeatures=max_features)
        # Noktalari birbirine baglamak icin Hamming mesafesi kullanan eslestirici
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.prev_gray = None
        self.prev_kp = None
        self.prev_des = None

    def estimate_shift(self, frame):
        """
        Girdi: Yeni kamera karesi
        Cikti: (dx, dy kayma miktari, gecerli nokta sayisi, cizimli goruntu)
        """
        # 1. Renkli goruntuyu gri tona cevir ve CLAHE ile kontrastini artir
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

        # 2. Goruntudeki belirgin kose/kenar noktalarini (kp) ve parmak izlerini (des) cikar
        kp, des = self.orb.detectAndCompute(gray, None)

        # Eger bu ilk kareyse sadece hafizaya al ve cik
        if self.prev_gray is None or des is None or self.prev_des is None:
            self.prev_gray = gray
            self.prev_kp = kp
            self.prev_des = des
            return 0.0, 0.0, 0, frame.copy()

        # 3. Onceki karedeki noktalar ile simdiki karedeki noktalari eslestir
        raw_matches = self.matcher.knnMatch(self.prev_des, des, k=2)
        good_matches = []
        for pair in raw_matches:
            if len(pair) == 2:
                m, n = pair
                # Lowe's Ratio Test: Sadece en guvenilir eslesmeleri kabul et
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

        vis_frame = frame.copy()
        if len(good_matches) < 10:
            self.prev_gray, self.prev_kp, self.prev_des = gray, kp, des
            return 0.0, 0.0, 0, vis_frame

        # Eslesen noktalarin eski ve yeni koordinatlarini listeye al
        src_pts = np.float32([self.prev_kp[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        # 4. RANSAC Algoritmasi: Hatali eslesmeleri (outlier) ayiklayip gercek hareketi bul
        matrix, inliers = cv2.estimateAffinePartial2D(
            src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=3.0
        )

        dx, dy, inlier_count = 0.0, 0.0, 0
        if matrix is not None and inliers is not None:
            inlier_mask = inliers.ravel().astype(bool)
            inlier_count = int(np.sum(inlier_mask))

            # Kamera saga gittiginde yerdeki nesneler sola kayar; bu yuzden eksi (-) ile carpilir
            dx = -float(matrix[0, 2])
            dy = -float(matrix[1, 2])

            # 5. Ekrana takip edilen noktalari (yesil) ve hareket cizgilerini (sari) ciz
            for p_old, p_new, valid in zip(src_pts, dst_pts, inlier_mask):
                if valid:
                    x1, y1 = int(p_old[0][0]), int(p_old[0][1])
                    x2, y2 = int(p_new[0][0]), int(p_new[0][1])
                    cv2.circle(vis_frame, (x2, y2), 3, (0, 255, 0), -1)
                    cv2.line(vis_frame, (x1, y1), (x2, y2), (0, 255, 255), 1)

        # Simdiki kareyi bir sonraki adim icin "onceki kare" olarak kaydet
        self.prev_gray = gray
        self.prev_kp = kp
        self.prev_des = des
        return dx, dy, inlier_count, vis_frame