"""app.py içindeki birim biçimlendirme ve Wikipedia yardımcı testleri."""

import sys
import urllib.request
from pathlib import Path

PROJE_KOK = Path(__file__).resolve().parent.parent
if str(PROJE_KOK) not in sys.path:
    sys.path.insert(0, str(PROJE_KOK))

import app


def test_kart_deger_formatla_birim_donusumleri():
    """Vücut kütlesi (g/kg) ve yaşam süresi (ay/yıl) birim dönüşümlerini doğrular."""
    assert app._kart_deger_formatla("5-1_AdultBodyMass_g", 541500.0, "{:,.1f} g") == "541.5 kg"
    assert app._kart_deger_formatla("5-1_AdultBodyMass_g", 450.0, "{:,.1f} g") == "450.0 g"
    assert app._kart_deger_formatla("17-1_MaxLongevity_m", 300.0, "{:,.1f} ay") == "25.0 yıl"
    assert app._kart_deger_formatla("17-1_MaxLongevity_m", 8.0, "{:,.1f} ay") == "8.0 ay"


def test_wikipedia_ozeti_hata_durumunda_none_doner(monkeypatch):
    """Ağ veya API hatasında _wikipedia_ozeti_getir fonksiyonunun None döndürdüğünü doğrular."""
    def _hata_firlat(*args, **kwargs):
        raise OSError("Bağlantı yok")

    monkeypatch.setattr(urllib.request, "urlopen", _hata_firlat)
    app._wikipedia_ozeti_getir.clear()
    assert app._wikipedia_ozeti_getir("Panthera leo") is None


def test_wikipedia_ozeti_tr_oncelikli_ve_ceviri_yedegi(monkeypatch):
    """Görselin EN'den, özetin ise önce TR'den yoksa çeviriden geldiğini doğrular."""
    def _sahte_api_tr_var(dil, baslik):
        if dil == "en":
            return {"thumbnail": {"source": "https://img/en.jpg"}, "extract": "English text"}
        return {"extract": "Türkçe özet"}

    monkeypatch.setattr(app, "_wikipedia_api_cek", _sahte_api_tr_var)
    app._wikipedia_ozeti_getir.clear()
    sonuc_tr = app._wikipedia_ozeti_getir("Panthera leo")
    assert sonuc_tr == {"gorsel_url": "https://img/en.jpg", "ozet": "Türkçe özet"}

    def _sahte_api_tr_yok(dil, baslik):
        if dil == "en":
            return {"thumbnail": {"source": "https://img/en.jpg"}, "extract": "English text"}
        return None

    monkeypatch.setattr(app, "_wikipedia_api_cek", _sahte_api_tr_yok)
    monkeypatch.setattr(app, "_ingilizce_metni_cevir", lambda metin: f"Çeviri: {metin}")
    app._wikipedia_ozeti_getir.clear()
    sonuc_ceviri = app._wikipedia_ozeti_getir("Panthera leo")
    assert sonuc_ceviri == {
        "gorsel_url": "https://img/en.jpg",
        "ozet": "Çeviri: English text",
    }


def test_ingilizce_metni_cevir_mymemory_yedegi(monkeypatch):
    """GoogleTranslator hata verdiğinde MyMemoryTranslator yedeğinin çalıştığını doğrular."""
    import deep_translator

    class _HataGoogle:
        def __init__(self, *args, **kwargs):
            pass

        def translate(self, text):
            raise RuntimeError("TooManyRequests")

    monkeypatch.setattr(deep_translator, "GoogleTranslator", _HataGoogle)
    monkeypatch.setattr(app, "_mymemory_cevir", lambda metin: "Türkçe yedek çeviri")
    assert app._ingilizce_metni_cevir("English text") == "Türkçe yedek çeviri"


def test_karsilastirma_tablosu_olustur():
    """İki türün ortak sayısal özelliklerinin birimlerle karşılaştırıldığını doğrular."""
    b1 = {
        "5-1_AdultBodyMass_g": 150000.0,
        "9-1_GestationLen_d": 110.0,
        "MSW05_Family": "Felidae",
    }
    b2 = {
        "5-1_AdultBodyMass_g": 50000.0,
        "9-1_GestationLen_d": 92.0,
        "MSW05_Family": "Felidae",
    }
    kars_df = app._karsilastirma_tablosu_olustur("Panthera leo", b1, "Acinonyx jubatus", b2)
    assert list(kars_df.columns) == ["Özellik", "Panthera leo", "Acinonyx jubatus"]
    assert kars_df.iloc[0].to_dict() == {
        "Özellik": "Vücut Kütlesi",
        "Panthera leo": "150.0 kg",
        "Acinonyx jubatus": "50.0 kg",
    }


def test_wikimedia_ses_url_hata_durumunda_none_doner(monkeypatch):
    """Wikimedia API hatasında _wikimedia_ses_url_getir fonksiyonunun None döndürdüğünü doğrular."""
    import requests

    def _hata_firlat(*args, **kwargs):
        raise OSError("Bağlantı yok")

    monkeypatch.setattr(requests, "get", _hata_firlat)
    app._wikimedia_ses_url_getir.clear()
    assert app._wikimedia_ses_url_getir("Panthera leo") is None


def test_wikimedia_ses_filtreleme_ve_onceliklendirme(monkeypatch):
    """Sesli makalelerin filtrelendiğini ve hayvan sesi anahtar kelimelerinin önceliklendiğini doğrular."""
    import requests

    class _SahteYanit:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "query": {
                    "pages": {
                        "1": {
                            "index": 1,
                            "title": "File:De Kaapse leeuw.ogg",
                            "imageinfo": [{"mime": "application/ogg", "url": "https://ex/leeuw.ogg"}],
                        },
                        "2": {
                            "index": 2,
                            "title": "File:Fr-lion.ogg",
                            "imageinfo": [{"mime": "application/ogg", "url": "https://ex/fr.ogg"}],
                        },
                        "3": {
                            "index": 3,
                            "title": "File:Panthera_leo_misc.ogg",
                            "imageinfo": [{"mime": "application/ogg", "url": "https://ex/misc.ogg"}],
                        },
                        "4": {
                            "index": 4,
                            "title": "File:Lionroar.wav",
                            "imageinfo": [{"mime": "audio/wav", "url": "https://ex/Lionroar.wav"}],
                        },
                    }
                }
            }

    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: _SahteYanit())
    app._wikimedia_ses_url_getir.clear()
    assert app._wikimedia_ses_url_getir("Panthera leo") == "https://ex/Lionroar.wav"


def test_canli_tahmin_girdisi_hazirla_medyan_doldurma():
    """Eksik özelliklerin medyan ile doldurulup kullanıcı girdilerinin korunduğunu doğrular."""
    import pandas as pd

    df = pd.DataFrame(
        {
            "5-1_AdultBodyMass_g": [100.0, 200.0, 300.0],
            "9-1_GestationLen_d": [30.0, 60.0, None],
        }
    )
    girdi = app._canli_tahmin_girdisi_hazirla(
        df,
        ["5-1_AdultBodyMass_g", "9-1_GestationLen_d"],
        {"5-1_AdultBodyMass_g": 500.0},
    )
    assert girdi == {"5-1_AdultBodyMass_g": 500.0, "9-1_GestationLen_d": 45.0}
