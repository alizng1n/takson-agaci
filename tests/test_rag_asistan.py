"""src.rag_asistan modülü için mini-RAG veri getirme ve hata toleransı testleri."""

import sys
from pathlib import Path

PROJE_KOK = Path(__file__).resolve().parent.parent
if str(PROJE_KOK) not in sys.path:
    sys.path.insert(0, str(PROJE_KOK))

from src.rag_asistan import (
    baglam_olustur,
    sorudan_takimlari_bul,
    sorudan_turleri_bul,
    yanit_uret,
)
from src.veri import pantheria_yukle


def test_sorudan_turleri_bul_turkce_ve_latince():
    """Sorudaki Türkçe ve Latince tür adlarının doğru eşleştiğini doğrular."""
    df = pantheria_yukle()
    assert "Acinonyx jubatus" in sorudan_turleri_bul(
        "Acinonyx jubatus (Çita) hakkında veri setindeki bilgiler neler?", df
    )
    karsilastirma = sorudan_turleri_bul("Aslan ile yunusu karşılaştır.", df)
    assert "Panthera leo" in karsilastirma
    assert "Tursiops truncatus" in karsilastirma


def test_sorudan_takimlari_bul_turkce_ve_latince():
    """Takım adlarının Türkçe ve Latince olarak yakalandığını doğrular."""
    assert "Carnivora" in sorudan_takimlari_bul("Etçiller takımı nasıldır?")
    assert "Rodentia" in sorudan_takimlari_bul("Rodentia tür sayısı kaçtır?")


def test_baglam_olustur_genel_ozet_ve_tur_karsilastirma():
    """Genel soruda özet istatistiklerin, tür sorusunda satır verisinin geldiğini doğrular."""
    df = pantheria_yukle()

    genel_baglam, turler, takimlar = baglam_olustur(
        "Veri setinde en çok tür hangi takımda bulunuyor?", df
    )
    assert turler == []
    assert takimlar == []
    assert "5416" in genel_baglam
    assert "Rodentia (Kemirgenler): 2277" in genel_baglam

    tur_baglam, eslesen_turler, _ = baglam_olustur(
        "Panthera leo ile Tursiops truncatus türlerini karşılaştır.", df
    )
    assert "Panthera leo" in eslesen_turler
    assert "Tursiops truncatus" in eslesen_turler
    assert "### Tür: Panthera leo" in tur_baglam
    assert "### Tür: Tursiops truncatus" in tur_baglam


def test_yanit_uret_mock_gemini(monkeypatch):
    """yanit_uret fonksiyonunun google-genai istemcisinden yanıt döndürdüğünü doğrular."""
    import google.genai as genai

    class _SahteYanit:
        text = "Test yanıtı"

    class _SahteModels:
        def generate_content(self, **kwargs):
            assert kwargs["config"].system_instruction
            return _SahteYanit()

    class _SahteClient:
        def __init__(self, api_key):
            assert api_key == "sahte-anahtar"
            self.models = _SahteModels()

    monkeypatch.setattr(genai, "Client", _SahteClient)
    metin, hata = yanit_uret("Soru?", "Bağlam", "sahte-anahtar")
    assert metin == "Test yanıtı"
    assert hata is None
