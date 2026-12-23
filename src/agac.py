"""Taksonomik ağaç üzerinde özyinelemeli gezinme, arama ve mesafe analizi modülü."""

from typing import Any


def agaci_yazdir(
    dugum: dict[str, Any],
    girinti: str = "",
    son_mu: bool = True,
    _kok_mu: bool = True,
) -> None:
    """Taksonomik ağacı terminalde ASCII dallarla özyinelemeli olarak yazdırır.

    Args:
        dugum: Yazdırılacak mevcut ağaç düğümü ('isim', 'seviye', 'alt_dallar').
        girinti: Mevcut satır için önek girinti metni.
        son_mu: Mevcut düğümün ebeveyninin son alt dalı olup olmadığı.
        _kok_mu: İç kullanım için kök düğüm bayrağı.
    """
    isim = dugum.get("isim", "Bilinmeyen")
    seviye = dugum.get("seviye", "Bilinmeyen")
    alt_dallar = dugum.get("alt_dallar", [])

    if _kok_mu and girinti == "":
        print(f"{isim} [{seviye}]")
        yeni_girinti = ""
    else:
        baglanti = "└── " if son_mu else "├── "
        print(f"{girinti}{baglanti}{isim} [{seviye}]")
        yeni_girinti = girinti + ("    " if son_mu else "│   ")

    toplam = len(alt_dallar)
    for indeks, alt_dugum in enumerate(alt_dallar):
        agaci_yazdir(
            alt_dugum,
            girinti=yeni_girinti,
            son_mu=(indeks == toplam - 1),
            _kok_mu=False,
        )


def tum_turleri_listele(dugum: dict[str, Any]) -> list[str]:
    """Ağaçtaki tüm yaprak düğümleri (türleri) özyinelemeli olarak listeler.

    Args:
        dugum: Aramaya başlanacak ağaç düğümü.

    Returns:
        Tüm tür isimlerini içeren liste.
    """
    alt_dallar = dugum.get("alt_dallar", [])
    if dugum.get("seviye") == "Tür" or not alt_dallar:
        return [dugum["isim"]]

    turler: list[str] = []
    for alt_dugum in alt_dallar:
        turler.extend(tum_turleri_listele(alt_dugum))
    return turler


def tur_yolu_bul(dugum: dict[str, Any], aranan_tur: str) -> list[str] | None:
    """Verilen tür adını ağaçta özyinelemeli arar ve kökten türe giden yolu döndürür.

    Arama yalnızca yaprak (Tür) düğümleri üzerinde, büyük/küçük harf duyarsız
    ve kısmi eşleşme destekleyecek şekilde yapılır.

    Args:
        dugum: Aramaya başlanacak ağaç düğümü.
        aranan_tur: Aranacak türün Türkçe veya Latince adı (kısmi olabilir).

    Returns:
        Kökten eşleşen türe kadar düğüm isimlerinin listesi; bulunamazsa None.
    """
    if not aranan_tur or not aranan_tur.strip():
        return None

    alt_dallar = dugum.get("alt_dallar", [])
    aranan = aranan_tur.strip().casefold()

    if dugum.get("seviye") == "Tür" or not alt_dallar:
        if aranan in dugum.get("isim", "").casefold():
            return [dugum["isim"]]
        return None

    for alt_dugum in alt_dallar:
        alt_yol = tur_yolu_bul(alt_dugum, aranan_tur)
        if alt_yol is not None:
            return [dugum["isim"]] + alt_yol

    return None


def ortak_ata_ve_mesafe(
    dugum: dict[str, Any], tur1: str, tur2: str
) -> dict[str, Any] | None:
    """İki tür arasındaki en yakın ortak atayı ve taksonomik adım mesafesini bulur.

    Args:
        dugum: Taksonomik ağacın kök düğümü.
        tur1: İlk türün adı (kısmi eşleşme desteklenir).
        tur2: İkinci türün adı (kısmi eşleşme desteklenir).

    Returns:
        Türler bulunursa 'tur1', 'tur2', 'ortak_ata', 'mesafe', 'yol1', 'yol2'
        anahtarlarını içeren sözlük; türlerden biri bulunamazsa None.
    """
    yol1 = tur_yolu_bul(dugum, tur1)
    yol2 = tur_yolu_bul(dugum, tur2)

    if yol1 is None or yol2 is None:
        return None

    ortak_indeks = 0
    for ad1, ad2 in zip(yol1, yol2):
        if ad1 == ad2:
            ortak_indeks += 1
        else:
            break

    ortak_indeks -= 1
    ortak_ata = yol1[ortak_indeks]
    mesafe = (len(yol1) - 1 - ortak_indeks) + (len(yol2) - 1 - ortak_indeks)

    return {
        "tur1": yol1[-1],
        "tur2": yol2[-1],
        "ortak_ata": ortak_ata,
        "mesafe": mesafe,
        "yol1": yol1,
        "yol2": yol2,
    }
