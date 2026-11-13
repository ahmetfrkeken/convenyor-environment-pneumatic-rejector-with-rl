"""
Konveyör hattı simülasyon ortamı (MDP)
Zaman adımı = 10 ms. Birimler: mm ve ms.

Hat düzeni:
  [KAMERA] ----------------------- [TETİK SENSÖRÜ]--[İTİCİ] --->
   x = 0                           x = L - Z          x = L
"""
import numpy as np


class KonveyorOrtami:
    # ---------- Fiziksel sabitler ----------
    DT = 10              # ms, bir simülasyon adımının süresi
    V_NOM = 1.0          # mm/ms (= 1 m/s), nominal bant hızı
    L = 500.0            # mm, kameradan iticiye olan mesafe
    Z = 100.0            # mm, tetik sensörünün itici öncesindeki mesafesi
    TOL = 10.0           # mm, iticinin etki penceresi (± bu kadar)
    GURULTU_STD = 0.06   # bant hızı dalgalanmasının şiddeti
    MIN_ARALIK = 50.0    # mm, iki ürün arasındaki en küçük boşluk
    URUN_OLASILIK = 0.25 # her adımda yeni ürün gelme olasılığı
    HATA_ORANI = 0.15    # ürünün hatalı olma olasılığı
    VALF_SOGUMA = 12     # adım, itici ateşledikten sonra valfin hazır olma süresi
    BOLUM_UZUNLUGU = 1000  # adım (= 10 saniye)

    # ---------- Eylem uzayı ----------
    HIZ_EYLEMLERI = [-1, 0, +1]          # hız seviyesini azalt / sabit / artır
    GECIKMELER = [70, 90, 110, 130]      # ms, tetik gecikmesi seçenekleri
    HIZ_SEVIYELERI = [0.70, 0.85, 1.00, 1.15, 1.30]  # motor hız komutu (V_NOM oranı)
    N_EYLEM = len(HIZ_EYLEMLERI) * len(GECIKMELER)   # 12

    # ---------- Durum uzayı ----------
    HIZ_ESIKLERI = [0.82, 0.94, 1.06, 1.18]   # -> 5 hız aralığı
    MESAFE_ESIKLERI = [100, 115, 200, 300]    # mm -> 5 mesafe aralığı
    N_DURUM = 5 * 5 * 2                       # 50

    # ---------- Ödül değerleri ----------
    R_DOGRU = +10.0     # hatalı ürün doğru atıldı
    R_KACAN = -10.0     # hatalı ürün kaçtı
    R_YANLIS = -5.0     # sağlam ürün yanlışlıkla atıldı
    R_BOS_ATIS = -0.5   # iticide ürün yokken ateşlendi
    R_HIZ_DEGISIM = -0.5  # hız seviyesi her değiştiğinde (ani değişim cezası)
    R_DEBI = +0.02      # her adımda, bant hızıyla orantılı debi ödülü

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.reset()

    # ------------------------------------------------------------
    def reset(self):
        self.t = 0
        self.seviye = 2          # hız komutu seviyesi (başta nominal)
        self.motor = 1.0         # motorun gerçek hızı (komutu gecikmeli takip eder)
        self.gurultu = 0.0       # hız dalgalanması (rastgele bozucu)
        self.hiz = 1.0           # enkoderin ölçtüğü anlık hız
        self.urunler = []        # bant üzerindeki ürünler (FIFO kuyruğu)
        self.planli_atislar = [] # tetiklenmiş, ateşlenmeyi bekleyen itici komutları
        self.valf_kalan = 0      # valfin hazır olmasına kalan adım
        self.sayac = {"dogru": 0, "kacan": 0, "yanlis": 0, "bos": 0}
        return self._durum()

    # ------------------------------------------------------------
    def _durum(self):
        """Sürekli değerleri ayrıklaştırıp tek bir durum numarasına çevirir (0..49)."""
        hiz_bin = int(np.digitize(self.hiz, self.HIZ_ESIKLERI))

        # iticiye en yakın hatalı ürünün mesafesi
        mesafeler = [self.L - u["x"] for u in self.urunler if u["hatali"]]
        d = min(mesafeler) if mesafeler else 1e9
        mesafe_bin = int(np.digitize(d, self.MESAFE_ESIKLERI))

        valf_hazir = int(self.valf_kalan == 0)
        return (hiz_bin * 5 + mesafe_bin) * 2 + valf_hazir

    # ------------------------------------------------------------
    def _dinamik_adim(self, gecikme_adim):
        """Fiziği 10 ms ilerletir, bu süredeki ödülü döndürür."""
        odul = 0.0

        # 1) Hız dinamiği
        hedef = self.HIZ_SEVIYELERI[self.seviye]
        self.motor += 0.25 * (hedef - self.motor)
        self.gurultu = 0.9 * self.gurultu + self.GURULTU_STD * self.rng.normal()
        self.hiz = float(np.clip(self.motor + self.gurultu, 0.3, 1.8))
        odul += self.R_DEBI * self.motor

        # 2) Ürünleri ilerlet
        ilerleme = self.hiz * self.V_NOM * self.DT   # mm / adım
        for u in self.urunler:
            u["x"] += ilerleme

        # 3) Tetik sensörü: hatalı ürün sensöre gelince seçilen gecikmeyle atış planla
        for u in self.urunler:
            if u["hatali"] and not u["tetik"] and (self.L - u["x"]) <= self.Z:
                u["tetik"] = True
                self.planli_atislar.append(self.t + gecikme_adim)

        # 4) Zamanı gelen atışları ateşle
        self.valf_kalan = max(0, self.valf_kalan - 1)
        zamani_gelen = [a for a in self.planli_atislar if a <= self.t]
        self.planli_atislar = [a for a in self.planli_atislar if a > self.t]
        for _ in zamani_gelen:
            if self.valf_kalan > 0:                   # valf hazır değil -> atış olmaz
                continue
            self.valf_kalan = self.VALF_SOGUMA
            hedef_urun = None
            for u in self.urunler:                    # itici penceresindeki ürün
                if abs(u["x"] - self.L) <= self.TOL:
                    hedef_urun = u
                    break
            if hedef_urun is None:
                odul += self.R_BOS_ATIS
                self.sayac["bos"] += 1
            else:
                self.urunler.remove(hedef_urun)
                if hedef_urun["hatali"]:
                    odul += self.R_DOGRU
                    self.sayac["dogru"] += 1
                else:
                    odul += self.R_YANLIS
                    self.sayac["yanlis"] += 1

        # 5) İticiyi geçip giden ürünler (hatalıysa kaçmıştır)
        kalanlar = []
        for u in self.urunler:
            if u["x"] > self.L + self.TOL:
                if u["hatali"]:
                    odul += self.R_KACAN
                    self.sayac["kacan"] += 1
            else:
                kalanlar.append(u)
        self.urunler = kalanlar

        # 6) Kameranın önüne yeni ürün gelmesi
        if (not self.urunler or self.urunler[-1]["x"] >= self.MIN_ARALIK) and self.rng.random() < self.URUN_OLASILIK:
            self.urunler.append({"x": 0.0,
                                 "hatali": bool(self.rng.random() < self.HATA_ORANI),
                                 "tetik": False})

        self.t += 1
        return odul

    # ------------------------------------------------------------
    def step(self, eylem):
        # Eylem numarasını (hız değişimi, gecikme) çiftine çevir
        hiz_eylem = self.HIZ_EYLEMLERI[eylem // len(self.GECIKMELER)]
        gecikme_adim = self.GECIKMELER[eylem % len(self.GECIKMELER)] // self.DT

        # Hız komutunu uygula, ani değişimi cezalandır
        eski = self.seviye
        self.seviye = int(np.clip(self.seviye + hiz_eylem, 0, 4))
        odul = self.R_HIZ_DEGISIM * abs(self.seviye - eski)

        # Bir adım ilerlet
        odul += self._dinamik_adim(gecikme_adim)

        # Bu adımda tetik olduysa, atışın sonucu da bu karar adımının içinde
        # görülür (ödül hemen, doğru eyleme bağlanır). Hız komutu bu sürede sabit kalır.
        while self.planli_atislar and self.t < self.BOLUM_UZUNLUGU:
            odul += self._dinamik_adim(gecikme_adim)

        bitti = self.t >= self.BOLUM_UZUNLUGU
        return self._durum(), odul, bitti, dict(self.sayac)


# ----------------------------------------------------------------
# Test: rastgele politika ve sabit politika karşılaştırması
# ----------------------------------------------------------------
if __name__ == "__main__":
    def calistir(politika, bolum=100):
        env = KonveyorOrtami(seed=0)
        toplam, dogru, kacan, yanlis = [], [], [], []
        for _ in range(bolum):
            s, bitti, g = env.reset(), False, 0.0
            while not bitti:
                s, r, bitti, info = env.step(politika(s))
                g += r
            toplam.append(g)
            dogru.append(info["dogru"]); kacan.append(info["kacan"]); yanlis.append(info["yanlis"])
        return np.mean(toplam), np.mean(dogru), np.mean(kacan), np.mean(yanlis)

    rng = np.random.default_rng(1)
    rastgele = lambda s: int(rng.integers(KonveyorOrtami.N_EYLEM))
    sabit = lambda s: 4 + 1   # hız sabit (0), gecikme 90 ms

    for ad, p in [("Rastgele", rastgele), ("Sabit gecikme", sabit)]:
        t, d, k, y = calistir(p)
        print(f"{ad:14s} ödül={t:7.1f}  doğru={d:5.1f}  kaçan={k:5.1f}  yanlış={y:5.1f}")