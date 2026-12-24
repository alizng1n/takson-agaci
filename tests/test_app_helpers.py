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
