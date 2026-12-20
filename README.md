# Random Forest ile Meme Kanseri Tümör Sınıflandırma

**Scikit-learn** kullanılarak geliştirilmiş bir makine öğrenmesi projesi. Model, hücre çekirdeği ölçümlerinden bir tümörün **iyi huylu (B)** mu yoksa **kötü huylu (M)** mu olduğunu tahmin ediyor.

<p align="center">
  <img src="rf-sonuclar.svg" alt="Model sonuçları" width="460">
</p>

## Veri seti

- **Kaynak:** Breast Cancer Wisconsin (Diagnostic) veri seti (`data.csv`)
- **Örnek sayısı:** 569 (357 iyi huylu, 212 kötü huylu)
- **Özellikler:** Yarıçap, doku, çevre, alan, pürüzsüzlük gibi 30 sayısal ölçüm
- **Hedef:** `diagnosis` sütunu (B / M)

## Yöntem

1. Veri **%80 eğitim / %20 test** olarak ayrıldı (`random_state=42`).
2. `RandomForestClassifier` modeli eğitildi.
3. Model; Accuracy, Precision, Recall ve F1-Score ile değerlendirildi.
4. Karmaşıklık matrisi **3 boyutlu, renkli bir grafikle** görselleştirildi.

## Sonuçlar

| Metrik | Değer |
|---|---|
| Accuracy (Doğruluk) | 0.9561 |
| Precision (Kesinlik) | 0.9524 |
| Recall (Duyarlılık) | 0.9302 |
| F1-Score | 0.9412 |

**Karmaşıklık matrisi** (114 test örneği):

| | Tahmin: B | Tahmin: M |
|---|:--:|:--:|
| **Gerçek: B** | 69 | 2 |
| **Gerçek: M** | 3 | 40 |

## Çalıştırma

```bash
pip install pandas numpy scikit-learn matplotlib
cd "Makine Öğrenmesi RandomForestClassifier"
python odev1.py
```

## Teknolojiler

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square)
