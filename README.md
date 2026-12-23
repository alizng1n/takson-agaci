# Taksonomik Ağaç ve Canlılar Kataloğu

Bu proje, **Mühendislikte Bilgisayar Uygulamaları I** dersi kapsamında geliştirilen modüler bir Python uygulamasıdır. Canlıların taksonomik sınıflandırmasını hiyerarşik ağaç veri yapısı ile modellemeyi, ekolojik ve biyolojik özelliklere göre analiz etmeyi, görselleştirmeyi ve makine öğrenmesi ile sınıf/takım tahmini yapmayı amaçlar.

## Veri Setleri

Proje iki farklı ölçekteki veri seti ile çalışmaktadır:

1. **Başlangıç Prototipi (45 Tür):**
   - `data/agac.json`: Hayvanlar alemini kapsayan 5 seviyeli taksonomik ağaç.
   - `data/turler.csv`: 45 temsilci türün 13 biyolojik özelliğini içeren veri seti.
2. **PanTHERIA Veri Seti (5.416 Memeli Türü):**
   - `data/pantheria.txt`: Açık erişimli PanTHERIA memeli ekolojisi veri seti.
   - `data/pantheria_agac.json`: PanTHERIA verisinden üretilen Memeliler taksonomik ağacı.

## Kurulum

Gerekli paketleri yüklemek için:

```bash
pip install -r requirements.txt
```

## Çalıştırma

### Terminal Arayüzü (45 Türlük Prototip)

```bash
python main.py
```

### Streamlit Web Arayüzü (PanTHERIA Atlası)

```bash
streamlit run app.py
```

## Testler

Birim testlerini çalıştırmak için:

```bash
pytest
```
