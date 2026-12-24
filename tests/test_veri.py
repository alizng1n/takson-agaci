"""src.veri modülü için Türkçe/bilimsel ad ve PanTHERIA arama testleri."""

import sys
from pathlib import Path

PROJE_KOK = Path(__file__).resolve().parent.parent
if str(PROJE_KOK) not in sys.path:
    sys.path.insert(0, str(PROJE_KOK))

from src.veri import (
    TAKIM_TR_SOZLUK,
    csv_yukle,
    pantheria_tur_bilgisi,
    pantheria_yukle,
    takim_etiketi,
    tur_bilgisi_getir,
)


def test_tur_bilgisi_getir_turkce_ve_bilimsel_ad():
    """Katalog aramasının hem Türkçe hem Latince adı büyük/küçük harf duyarsız bulduğunu doğrular."""
    df = csv_yukle()
    tr_sonuc = tur_bilgisi_getir(df, "aslan")
    lat_sonuc = tur_bilgisi_getir(df, "PANTHERA LEO")

    assert tr_sonuc is not None
    assert lat_sonuc is not None
    assert tr_sonuc["tur_adi"] == "Aslan"
    assert lat_sonuc["tur_adi"] == "Aslan"


def test_pantheria_tur_bilgisi_yedek_arama():
    """Katalogda olmayan bir memeli türünün PanTHERIA veri setinden bulunabildiğini doğrular."""
    pantheria_df = pantheria_yukle()
    sonuc = pantheria_tur_bilgisi(pantheria_df, "acInonyx jubatus")

    assert sonuc is not None
    assert sonuc["MSW05_Order"] == "Carnivora"
    assert sonuc["MSW05_Family"] == "Felidae"
    assert sonuc["MSW05_Genus"] == "Acinonyx"


def test_takim_tr_sozluk_ve_takim_etiketi():
    """Tüm PanTHERIA takımlarının sözlükte bulunduğunu ve takim_etiketi biçimini doğrular."""
    pantheria_df = pantheria_yukle()
    tum_takimlar = set(pantheria_df["MSW05_Order"].astype(str).unique())
    assert tum_takimlar.issubset(set(TAKIM_TR_SOZLUK.keys()))

    assert takim_etiketi("Carnivora") == "Carnivora (Etçiller)"
    assert takim_etiketi("Chiroptera") == "Chiroptera (Yarasalar)"
    assert takim_etiketi("BilinmeyenTakim") == "BilinmeyenTakim"
