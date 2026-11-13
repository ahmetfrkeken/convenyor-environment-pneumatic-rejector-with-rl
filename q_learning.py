"""
Q-learning eğitimi: konveyör hattında hız ve tetik gecikmesi kontrolü
Çalıştırma:  python3 egitim.py   (konveyor_ortami.py ile aynı klasörde olmalı)
"""
import time
import numpy as np
import matplotlib.pyplot as plt
from environment import KonveyorOrtami as Ortam

# ---------------- Hiperparametreler ----------------
ALFA_BASLA = 0.3      # öğrenme oranı başta büyük (hızlı öğrenir)
ALFA_SON = 0.02       # sonda küçük (gürültüye az tepki verir, değerler oturur)
GAMMA = 0.95          # iskonto faktörü
BOLUM = 4000          # eğitim bölümü sayısı
EPS_BASLA = 1.0       # başta tamamen rastgele keşif
EPS_SON = 0.05        # sonda %5 keşif
EPS_AZALMA = 0.6      # keşif, eğitimin ilk %60'ında azalır
DEGERLENDIRME_ARALIGI = 250   # kaç bölümde bir greedy performans ölçülsün

rng = np.random.default_rng(5)
Q = np.zeros((Ortam.N_DURUM, Ortam.N_EYLEM))      # Q tablosu: 50 x 12
ziyaret = np.zeros_like(Q)                         # hangi (durum, eylem) kaç kez denendi


def epsilon_greedy(durum, eps):
    """Olasılık eps ile rastgele eylem, aksi halde Q tablosundaki en iyi eylem."""
    if rng.random() < eps:
        return int(rng.integers(Ortam.N_EYLEM))
    return int(np.argmax(Q[durum]))


def degerlendir(politika, bolum=100, seed=0):
    """Bir politikayı keşifsiz çalıştırıp ortalama sonuçları döndürür."""
    env = Ortam(seed=seed)
    odul, dogru, kacan, yanlis = [], [], [], []
    for _ in range(bolum):
        s, bitti, toplam = env.reset(), False, 0.0
        while not bitti:
            s, r, bitti, bilgi = env.step(politika(s))
            toplam += r
        odul.append(toplam)
        dogru.append(bilgi["dogru"]); kacan.append(bilgi["kacan"]); yanlis.append(bilgi["yanlis"])
    return {"odul": np.mean(odul), "dogru": np.mean(dogru),
            "kacan": np.mean(kacan), "yanlis": np.mean(yanlis)}


# ---------------- Eğitim döngüsü ----------------
env = Ortam(seed=3)
bolum_odulleri = []
degerlendirme_noktalari = []     # (bölüm no, greedy ortalama ödül)
t0 = time.time()

for bolum in range(BOLUM):
    eps = max(EPS_SON, EPS_BASLA - (EPS_BASLA - EPS_SON) * bolum / (EPS_AZALMA * BOLUM))
    alfa = ALFA_BASLA + (ALFA_SON - ALFA_BASLA) * bolum / BOLUM
    s, bitti, toplam = env.reset(), False, 0.0

    while not bitti:
        a = epsilon_greedy(s, eps)
        s2, r, bitti, _ = env.step(a)

        # Q-learning formülünün uygulanması:  Q(s,a) <- Q(s,a) + alfa * [r + gamma * max Q(s',a') - Q(s,a)]
        hedef = r + (0.0 if bitti else GAMMA * np.max(Q[s2]))
        Q[s, a] += alfa * (hedef - Q[s, a])
        ziyaret[s, a] += 1

        s, toplam = s2, toplam + r

    bolum_odulleri.append(toplam)

    if (bolum + 1) % DEGERLENDIRME_ARALIGI == 0:
        sonuc = degerlendir(lambda d: int(np.argmax(Q[d])), bolum=20, seed=100)
        degerlendirme_noktalari.append((bolum + 1, sonuc["odul"]))
        print(f"Bölüm {bolum+1:5d} | eps={eps:.2f} | greedy ödül={sonuc['odul']:7.1f} "
              f"| süre={time.time()-t0:.0f} sn", flush=True)

np.save("q_tablosu.npy", Q)

# ---------------- Karşılaştırma ----------------
print("\nFinal karşılaştırma (100 bölüm, aynı rastgelelik):")
sabit_eylem = 1 * len(Ortam.GECIKMELER) + Ortam.GECIKMELER.index(90)   # hız sabit, 90 ms
politikalar = {
    "Rastgele": lambda d: int(rng.integers(Ortam.N_EYLEM)),
    "Sabit gecikme (90 ms)": lambda d: sabit_eylem,
    "Q-learning": lambda d: int(np.argmax(Q[d])),
}
sonuclar = {ad: degerlendir(p) for ad, p in politikalar.items()}
for ad, s in sonuclar.items():
    print(f"{ad:22s} ödül={s['odul']:7.1f}  doğru={s['dogru']:5.1f}  "
          f"kaçan={s['kacan']:5.1f}  yanlış={s['yanlis']:4.1f}")

# ---------------- Grafikler ----------------
fig, eksenler = plt.subplots(1, 3, figsize=(17, 4.8))

# 1) Öğrenme eğrisi
ax = eksenler[0]
pencere = 100
hareketli = np.convolve(bolum_odulleri, np.ones(pencere) / pencere, mode="valid")
ax.plot(np.arange(pencere, BOLUM + 1), hareketli, label="Eğitim ödülü (100 bölüm ort.)", alpha=0.8)
ax.plot(*zip(*degerlendirme_noktalari), "o-", label="Greedy değerlendirme", color="tab:green")
ax.axhline(sonuclar["Sabit gecikme (90 ms)"]["odul"], color="tab:orange", ls="--", label="Sabit gecikme")
ax.axhline(sonuclar["Rastgele"]["odul"], color="tab:red", ls=":", label="Rastgele")
ax.set_ylim(max(-400, min(hareketli) - 20), None)
ax.set_xlabel("Bölüm"); ax.set_ylabel("Bölüm başına toplam ödül")
ax.set_title("Öğrenme eğrisi"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

# 2) Yöntem karşılaştırması
ax = eksenler[1]
adlar = list(sonuclar.keys())
x = np.arange(len(adlar)); g = 0.27
ax.bar(x - g, [sonuclar[a]["dogru"] for a in adlar], g, label="Doğru atılan hatalı", color="tab:green")
ax.bar(x, [sonuclar[a]["kacan"] for a in adlar], g, label="Kaçan hatalı", color="tab:red")
ax.bar(x + g, [sonuclar[a]["yanlis"] for a in adlar], g, label="Yanlışlıkla atılan sağlam", color="tab:gray")
ax.set_xticks(x); ax.set_xticklabels(["Rastgele", "Sabit\ngecikme", "Q-learning"])
ax.set_ylabel("Bölüm başına ortalama ürün sayısı")
ax.set_title("Yöntem karşılaştırması"); ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

# 3) Öğrenilen gecikme politikası (karar anı: mesafe aralığı 1, valf hazır)
ax = eksenler[2]
hiz_adlari = ["çok\nyavaş", "yavaş", "normal", "hızlı", "çok\nhızlı"]
temsili_hiz = [0.76, 0.88, 1.00, 1.12, 1.25]
ideal = [Ortam.Z / v for v in temsili_hiz]          # ideal gecikme ~ Z / hız
secilen, renkler = [], []
for hb in range(5):
    s = (hb * 5 + 1) * 2 + 1
    if ziyaret[s].sum() == 0:
        secilen.append(np.nan)
    else:
        secilen.append(Ortam.GECIKMELER[int(np.argmax(Q[s])) % len(Ortam.GECIKMELER)])
ax.bar(range(5), secilen, color="tab:blue", label="Ajanın seçtiği gecikme")
ax.plot(range(5), ideal, "k--o", label="Teorik ideal (Z / hız)")
ax.set_xticks(range(5)); ax.set_xticklabels(hiz_adlari)
ax.set_ylim(40, 150); ax.set_ylabel("Tetik gecikmesi (ms)")
ax.set_title("Öğrenilen politika: hıza göre gecikme"); ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("sonuclar.png", dpi=130)
print("\nGrafik kaydedildi: sonuclar.png | Q tablosu kaydedildi: q_tablosu.npy")
plt.show()