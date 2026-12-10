# 🔊 Sesten Motor / Rulman Arıza Tespiti (CNN)

Bir motorun çalışma sesini dinleyip **sağlıklı mı, arızalı mı** olduğunu yapay zekâ ile söyleyen sistem.
Ses, **mel-spektrograma** (sesin "ısı haritası" görüntüsü) çevrilir; bu görüntü PyTorch ile eğitilmiş bir
**evrişimli sinir ağına (CNN)** verilir ve model arıza tipini sınıflandırır.

## Sınıflar

| Etiket | Anlamı |
|---|---|
| `S_N` | Sağlıklı, normal çalışma |
| `S_IR` | İç bilezik arızası (sürtme / vuruntu) |
| `S_OR` | Dış bilezik arızası (rulman hasarı) |

## Nasıl çalışır?

```
Ses kaydı (.mp3/.wav) ──► librosa: mel-spektrogram (128 mel) ──► 128×128 görüntü
        ──► CNN (2× Conv + MaxPool, 2× Dense) ──► S_N / S_IR / S_OR
```

- **Model:** 2 evrişim katmanı (16 ve 32 filtre), ReLU, MaxPool, ardından 128 nöronlu tam bağlantılı katman.
- **Eğitim:** %80 eğitim / %20 test, Adam (lr=0.001), 10 epoch. Apple Silicon'da Metal (MPS) GPU ile eğitildi.
- **Çıktı:** Karar + sesin renkli spektrogram görseli.

## Dosyalar

| Dosya | Görevi |
|---|---|
| `cnn_egitimi.py` | Spektrogram veri setiyle modeli eğitir, test doğruluğunu yazar, `motor_ariza_modeli.pth` kaydeder |
| `canli_test.py` | Veri setinden rastgele bir spektrogramı modele sorar |
| `disaridan_ses_testi.py` | Dışarıdan bir ses dosyasını spektrograma çevirip teşhis eder ve ısı haritasını gösterir |
| `Test.py` | Deneme betiği |
| `motor_ariza_modeli.pth` | Eğitilmiş model ağırlıkları |

## Çalıştırma

```bash
pip install -r requirements.txt
python disaridan_ses_testi.py      # dosyadaki test_edilecek_ses değişkenine kendi sesini yaz
```

Eğitim için `spektrogram_veriseti/S_N`, `S_IR`, `S_OR` klasörlerine spektrogram görüntülerini koyup
`python cnn_egitimi.py` çalıştır. (Veri seti ve ses dosyaları depoya dahil değildir.)

## Yol haritası

- [ ] Raspberry Pi + mikrofon ile internetsiz çalışan, cepte taşınabilir "motor stetoskobu"
- [ ] Gerçek araç/sanayi motor sesleriyle veri setini büyütmek, karışıklık matrisiyle raporlamak
- [ ] 3D baskı kutu ve ekranlı arayüz

---
Geliştiren: **Baran Çiçek** · SUBÜ Hendek MYO, Dijital Dönüşüm Elektroniği
