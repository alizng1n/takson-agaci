"""src.agac modülü için pytest birim testleri."""

import sys
from pathlib import Path

import pytest

PROJE_KOK = Path(__file__).resolve().parent.parent
if str(PROJE_KOK) not in sys.path:
    sys.path.insert(0, str(PROJE_KOK))

from src.agac import ortak_ata_ve_mesafe, tum_turleri_listele, tur_yolu_bul
from src.veri import agac_yukle


@pytest.fixture(scope="module")
def ornek_agac():
    """data/agac.json dosyasından prototip taksonomik ağacı yükler."""
    return agac_yukle()


def test_tum_turleri_listele_sayisi(ornek_agac):
    """Ağaçtaki tüm yaprak türlerin eksiksiz listelendiğini doğrular."""
    turler = tum_turleri_listele(ornek_agac)
    assert len(turler) == 45
    assert "Aslan (Panthera leo)" in turler
    assert "Bal Arısı (Apis mellifera)" in turler


def test_tur_yolu_bul_buyuk_kucuk_harf_ve_kismi(ornek_agac):
    """Türkçe ve Latince kısmi aramaların kökten türe tam yolu verdiğini doğrular."""
    yol_tr = tur_yolu_bul(ornek_agac, "aslan")
    yol_lat = tur_yolu_bul(ornek_agac, "PANTHERA LEO")

    beklenen_yol = [
        "Hayvanlar (Animalia)",
        "Kordalılar (Chordata)",
        "Memeliler (Mammalia)",
        "Etçiller (Carnivora)",
        "Aslan (Panthera leo)",
    ]
    assert yol_tr == beklenen_yol
    assert yol_lat == beklenen_yol


def test_tur_yolu_bul_olmayan_tur(ornek_agac):
    """Ağaçta bulunmayan veya boş tür aramalarının None döndürdüğünü doğrular."""
    assert tur_yolu_bul(ornek_agac, "Tekboynuz") is None
    assert tur_yolu_bul(ornek_agac, "   ") is None


def test_ortak_ata_ve_mesafe_farkli_duzeyler(ornek_agac):
    """Farklı taksonomik düzeylerdeki türler için ortak ata ve mesafeyi doğrular."""
    aynı_takim = ortak_ata_ve_mesafe(ornek_agac, "Aslan", "Kurt")
    assert aynı_takim is not None
    assert aynı_takim["ortak_ata"] == "Etçiller (Carnivora)"
    assert aynı_takim["mesafe"] == 2

    ayni_sinif = ortak_ata_ve_mesafe(ornek_agac, "Aslan", "Yunus")
    assert ayni_sinif is not None
    assert ayni_sinif["ortak_ata"] == "Memeliler (Mammalia)"
    assert ayni_sinif["mesafe"] == 4

    ayni_sube = ortak_ata_ve_mesafe(ornek_agac, "Aslan", "Kartal")
    assert ayni_sube is not None
    assert ayni_sube["ortak_ata"] == "Kordalılar (Chordata)"
    assert ayni_sube["mesafe"] == 6


def test_ortak_ata_ve_mesafe_bulunamayan_tur(ornek_agac):
    """Türlerden biri ağaçta yoksa None döndürdüğünü doğrular."""
    assert ortak_ata_ve_mesafe(ornek_agac, "Aslan", "Ejderha") is None
