# Bilgisayarla Görme Projesi

MCADS bildirisi için hazırlanan deneysel segmentasyon projesi. Bu repoda U-Net, U-Net++ ve DeepLabV3+ modelleri ResNet18 encoder ile MoNuSeg, DSB2018 ve EM veri setlerinde denenmiştir. Ek olarak TNBC üzerinde zero-shot transfer testi yapılmıştır.

## Kurulum

Python 3.11 ile çalıştırıldı. CUDA kullanılacaksa önce PyTorch kurulmalı:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Veri setleri repoya eklenmedi. Beklenen klasör yapısı:

```text
data/
  MoNuSeg/train/images, train/masks, test/images, test/masks
  DSB2018/train/images, train/masks, test/images, test/masks
  EM/train/images, train/masks, test/images, test/masks
  TNBC/train/images, train/masks, test/images, test/masks
```

TNBC için eğitim yapılmadı; zero-shot testte sadece `test/images` ve `test/masks` kullanılıyor.

## Çalıştırma

Ayarlar `src/train_config.py` içinden değiştiriliyor.

```bash
python src/train.py
```

Önemli ayarlar:

- `DATASET`: `monuseg`, `dsb2018`, `em` veya `all`
- `DATASET_LIST`: `DATASET = "all"` iken çalışacak veri setleri
- `PATCH_TRAIN`: `True` patch tabanlı eğitim, `False` resize tabanlı eğitim
- `MODEL_LIST`: `unet`, `unetpp`, `deeplabv3p`

Resize ile eğitilen checkpointleri orijinal boyuta geri ölçekleyerek test etmek için:

```bash
python src/evaluate_resize_restore.py
```

TNBC zero-shot testi için:

```bash
python src/test_zeroshot.py
```

## Sonuçlar

Checkpoint dosyaları (`*.pth`) repoya konmadı. Toplam model ağırlığı yaklaşık 2.86 GB olduğu için GitHub için uygun değil. CSV/JSON metrikleri ve eğitim grafikleri repoda duruyor.

Patch tabanlı supervised test sonuçları:

| Dataset | Model | IoU | Dice |
| --- | --- | ---: | ---: |
| MoNuSeg | U-Net | 70.05 | 82.33 |
| MoNuSeg | U-Net++ | 70.24 | 82.46 |
| MoNuSeg | DeepLabV3+ | 68.07 | 80.95 |
| DSB2018 | U-Net | 85.71 | 92.03 |
| DSB2018 | U-Net++ | 85.96 | 92.19 |
| DSB2018 | DeepLabV3+ | 83.98 | 90.99 |
| EM | U-Net | 86.32 | 92.61 |
| EM | U-Net++ | 87.30 | 93.18 |
| EM | DeepLabV3+ | 80.60 | 89.22 |

Resize-restore test sonuçları:

| Dataset | Model | IoU | Dice |
| --- | --- | ---: | ---: |
| MoNuSeg | U-Net | 50.19 | 66.52 |
| MoNuSeg | U-Net++ | 56.78 | 72.32 |
| MoNuSeg | DeepLabV3+ | 40.41 | 57.42 |
| DSB2018 | U-Net | 82.06 | 89.47 |
| DSB2018 | U-Net++ | 82.37 | 89.66 |
| DSB2018 | DeepLabV3+ | 75.71 | 84.21 |
| EM | U-Net | 62.00 | 76.35 |
| EM | U-Net++ | 69.37 | 81.81 |
| EM | DeepLabV3+ | 60.91 | 75.57 |

TNBC zero-shot tarafında en iyi sonuç patch MoNuSeg U-Net ile geldi: IoU 64.08, Dice 77.55. Patch MoNuSeg U-Net++ de yakın sonuç verdi: IoU 62.37, Dice 76.18. EM kaynaklı modeller TNBC'ye iyi aktarılmadı; özellikle recall çok düşük kaldığı için Dice neredeyse sıfıra indi.

Detaylı dosyalar:

- `results_final_patch/summary.csv`
- `results_final_resize/summary_resize_restore.csv`
- `results_zeroshot_tnbc/summary.csv`

Checkpointleri tekrar kullanmak için dosyaları şu yapıya elle koymak gerekiyor:

```text
results_final_patch/<dataset>/<model>/best_model.pth
results_final_resize/<dataset>/<model>/best_model.pth
```
