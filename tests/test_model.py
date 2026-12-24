"""src.model ve main.py model kaydetme/yükleme akışı için pytest birim testleri."""

import sys
from pathlib import Path

import pytest

PROJE_KOK = Path(__file__).resolve().parent.parent
if str(PROJE_KOK) not in sys.path:
    sys.path.insert(0, str(PROJE_KOK))

import main as cli_main
from src.model import (
    MODELS_DIZINI,
    PantheriaSiniflandirici,
    TurSiniflandirici,
    goreli_yol_metni,
)
from src.veri import csv_yukle, ozellik_sutunlari, pantheria_yukle


def test_tur_siniflandirici_kaydet_ve_yukle(tmp_path):
    """TurSiniflandirici modelinin diske kaydedilip yüklenebildiğini doğrular."""
    df = csv_yukle()
    model = TurSiniflandirici("rf")
    sonuc = model.egit_ve_degerlendir(df)

    model_yolu = tmp_path / "tur_rf.joblib"
    kaydedilen = model.kaydet(model_yolu)
    assert kaydedilen.exists()

    yuklenen = TurSiniflandirici.yukle(model_yolu)
    assert yuklenen.egitildi is True
    assert yuklenen.model_tipi == "rf"
    assert yuklenen.son_sonuc is not None
    assert yuklenen.son_sonuc["accuracy"] == pytest.approx(sonuc["accuracy"])

    ornek = {sutun: int(df.iloc[0][sutun]) for sutun in ozellik_sutunlari(df)}
    assert yuklenen.tahmin_et(ornek) == model.tahmin_et(ornek)


def test_egitilmemis_model_kaydet_hata_verir(tmp_path):
    """Eğitilmemiş bir modelin kaydedilmeye çalışıldığında hata fırlattığını doğrular."""
    model = TurSiniflandirici("rf")
    with pytest.raises(RuntimeError):
        model.kaydet(tmp_path / "bos.joblib")


def test_olmayan_model_yukle_hata_verir(tmp_path):
    """Mevcut olmayan bir model dosyası yüklenirken FileNotFoundError fırlatılır."""
    with pytest.raises(FileNotFoundError):
        TurSiniflandirici.yukle(tmp_path / "yok.joblib")


def test_pantheria_siniflandirici_kaydet_ve_yukle(tmp_path):
    """PantheriaSiniflandirici modelinin joblib ile kaydedilip yüklendiğini doğrular."""
    df = pantheria_yukle()
    model = PantheriaSiniflandirici("rf")
    sonuc = model.egit_ve_degerlendir(df, min_ornek=100, hedef_sutun="MSW05_Order")

    model_yolu = tmp_path / "pantheria_rf.joblib"
    model.kaydet(model_yolu)
    yuklenen = PantheriaSiniflandirici.yukle(model_yolu)

    assert yuklenen.egitildi is True
    assert yuklenen.siniflar == sonuc["siniflar"]


def test_main_kayitli_modeli_yeniden_egitmeden_yukler(tmp_path, monkeypatch):
    """main._rf_model_getir_veya_egit ilk çağrıda eğitip sonra diskten yükler."""
    df = csv_yukle()
    gecici_yol = tmp_path / "tur_rf.joblib"
    monkeypatch.setattr(cli_main, "TUR_RF_MODEL_YOLU", gecici_yol)

    ilk_model = cli_main._rf_model_getir_veya_egit(df)
    assert gecici_yol.exists()
    assert ilk_model.egitildi is True

    def _egit_cagrilmamali(*args, **kwargs):
        raise AssertionError("Kayıtlı model varken yeniden eğitim yapılmamalıdır.")

    monkeypatch.setattr(TurSiniflandirici, "egit_ve_degerlendir", _egit_cagrilmamali)
    ikinci_model = cli_main._rf_model_getir_veya_egit(df)
    assert ikinci_model.egitildi is True


def test_detayli_tahmin_et_ilk_uc_ve_onemli_ozellikler():
    """detayli_tahmin_et metodunun ilk 3 sınıf ve en etkili 3 özelliği döndürdüğünü doğrular."""
    df = csv_yukle()
    model = TurSiniflandirici("rf")
    model.egit_ve_degerlendir(df)

    ornek = {sutun: int(df.iloc[0][sutun]) for sutun in ozellik_sutunlari(df)}
    sonuc = model.detayli_tahmin_et(ornek, ilk_n=3)

    assert len(sonuc["en_olasi_siniflar"]) == 3
    assert len(sonuc["onemli_ozellikler"]) == 3
    assert sonuc["en_olasi_siniflar"][0][0] == sonuc["tahmin"]
    olasiliklar = [p for _, p in sonuc["en_olasi_siniflar"]]
    assert olasiliklar == sorted(olasiliklar, reverse=True)


def test_goreli_yol_metni():
    """Proje içi model yolunun göreli POSIX formatında döndüğünü doğrular."""
    assert goreli_yol_metni(MODELS_DIZINI / "tur_rf.joblib") == "models/tur_rf.joblib"
