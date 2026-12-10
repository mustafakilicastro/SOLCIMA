# SOLCIMA — Solar Sunspot & Magnetic Field Detection and Area Analysis Pipeline

![Status](https://img.shields.io/badge/Status-Experimental%20%2F%20Testing-orange)
![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![IDE](https://img.shields.io/badge/IDE-PyCharm-000000?logo=pycharm)

**SOLCIMA**, güneş gözlem görüntülerinden (özellikle SOHO/MDI-HMI ve benzeri tam disk süreklilik şiddeti $I_c$ ile manyetogram $B$ verilerinden) güneş lekelerinin ve ilişkili **manyetik alan** bölgelerinin tespiti, umbra/penumbra eşikleme (thresholding), kenar kararması (limb darkening) düzeltmesi, Stonyhurst heliografik koordinat dönüşümü ve Maunder kelebek diyagramı üretimi için geliştirilen modüler bir Python analiz aracıdır.

> [!WARNING]
> **Geliştirme ve Test Aşaması Bildirimi (Alpha / Testing Phase):**
> Bu yazılım şu anda aktif geliştirme ve doğrulama aşamasındadır. Eşik belirleme algoritmaları, manyetik alan tespit modülleri, kenar kararması düzeltme katsayıları ve alan hesaplama yöntemleri farklı gözlem dönemleri (ör. 2010–2017 veri setleri) üzerinde test edilmektedir. Modül isimleri, girdi formatları ve çıktı yapıları güncellenebilir.

---

## Özellikler ve Modül Yapısı

- **Veri Erişimi ve Ön İşleme (`io_utils.py`, `limb_darkening.py`):** FTP üzerinden güneş görüntülerinin ($I_c$ ve $B$) çekilmesi, okunması ve SOHO verileri için kenar kararması (limb-darkening) düzeltmesi.
- **Leke ve Manyetik Alan Tespiti (`thresholding.py`, `detection.py`):** ROI (Region of Interest) tabanlı adaptif ve optimum eşik değerleriyle güneş lekesi, umbra/penumbra sınırları ve karşılık gelen manyetik alan ($B$) bileşenlerinin tespiti.
- **Heliografik Koordinat ve Alan Hesabı (`coordinates.py`, `calculation.py`):** Tespit edilen lekelerin ve manyetik bölgelerin piksel koordinatlarından Stonyhurst enlem/boylam koordinatlarına dönüştürülmesi ve izdüşüm düzeltmeli gerçek alanlarının hesaplanması.
- **Görselleştirme (`visualization.py`):** Gama-şiddet (gamma-intensity) profilleri, zaman serisi alan grafikleri ve güneş çevrimi kelebek diyagramlarının (butterfly diagram) çizimi.

---

## Geliştirme Ortamı, Kurulum ve Çalıştırma Durumu

> [!NOTE]
> - Bu yazılım **PyCharm** geliştirme ortamı (IDE) kullanılarak hazırlanmıştır.
> - Proje henüz **test aşamasında** olduğu için kurulum paketi ve erken sürüm (release) dağıtımı henüz paylaşıma açılmamıştır.
> - Test süreci devam ettiğinden yazılımın terminal üzerinden veya **arka planda (background) bağımsız bir betik olarak çalıştırılması** şu aşamada desteklenmeyebilir / kararlı çalışmayabilir.
> - Algoritma doğrulamaları tamamlandığında kurulum adımları ve kullanım kılavuzu bu bölüme eklenecektir.

---

## Yol Haritası (TODO)

- [ ] Süreklilik şiddeti ($I_c$) ve manyetik alan ($B$) kayıt modüllerinin (`nspots_ic_B_save` varyantları) tek bir kararlı yapıda birleştirilmesi
- [ ] SOHO ve yer tabanlı gözlem verileri için otomatik kalibrasyon parametrelerinin doğrulanması
- [ ] Arka planda ve komut satırından (`argparse`) bağımsız betik çalıştırma desteğinin eklenmesi
- [ ] Kararlı ilk sürüm ve kurulum dokümantasyonunun yayımlanması
