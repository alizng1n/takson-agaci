"""Veri yükleme ve tür bilgisi sorgulama modülü."""

import json
from pathlib import Path
from typing import Any

import pandas as pd

PROJE_KOK: Path = Path(__file__).resolve().parent.parent
AGAC_YOLU: Path = PROJE_KOK / "data" / "agac.json"
CSV_YOLU: Path = PROJE_KOK / "data" / "turler.csv"
PANTHERIA_YOLU: Path = PROJE_KOK / "data" / "pantheria.txt"
PANTHERIA_AGAC_YOLU: Path = PROJE_KOK / "data" / "pantheria_agac.json"

_KIMLIK_SUTUNLARI = {"tur_adi", "bilimsel_ad", "sinif"}
_PANTHERIA_TAKSONOMI = [
    "MSW05_Order",
    "MSW05_Family",
    "MSW05_Genus",
    "MSW05_Binomial",
]

TAKIM_TR_SOZLUK: dict[str, str] = {
    "Afrosoricida": "Tenrekler ve Altın Köstebekler",
    "Artiodactyla": "Çift Toynaklılar",
    "Carnivora": "Etçiller",
    "Cetacea": "Balinalar ve Yunuslar",
    "Chiroptera": "Yarasalar",
    "Cingulata": "Armadillolar",
    "Dasyuromorphia": "Etçil Keseliler",
    "Dermoptera": "Uçan Makiler",
    "Didelphimorphia": "Keseli Sıçanlar",
    "Diprotodontia": "İki Ön Dişliler",
    "Erinaceomorpha": "Kirpiler",
    "Hyracoidea": "Hirakslar",
    "Lagomorpha": "Tavşanımsılar",
    "Macroscelidea": "Fil Sivri Fareleri",
    "Microbiotheria": "Monito del Monte Keselileri",
    "Monotremata": "Tek Delikliler",
    "Notoryctemorphia": "Keseli Köstebekler",
    "Paucituberculata": "Fındıkçı Keseliler",
    "Peramelemorphia": "Keseli Porsuklar",
    "Perissodactyla": "Tek Toynaklılar",
    "Pholidota": "Pangolinler",
    "Pilosa": "Tembel Hayvanlar ve Karıncayiyenler",
    "Primates": "Primatlar",
    "Proboscidea": "Hortumlular",
    "Rodentia": "Kemirgenler",
    "Scandentia": "Ağaç Sivri Fareleri",
    "Sirenia": "Deniz İnekleri",
    "Soricomorpha": "Sivri Fareler ve Köstebekler",
    "Tubulidentata": "Boru Dişliler",
}


def takim_etiketi(takim_adi: str) -> str:
    """Takım adını sözlükte varsa 'Takım (Türkçe)' biçiminde, yoksa olduğu gibi döndürür."""
    temiz = str(takim_adi).strip()
    turkce = TAKIM_TR_SOZLUK.get(temiz)
    if turkce:
        return f"{temiz} ({turkce})"
    return temiz


def agac_yukle(dosya_yolu: str | Path = AGAC_YOLU) -> dict[str, Any]:
    """Taksonomik ağaç JSON dosyasını UTF-8 kodlamasıyla okuyup sözlük döndürür.

    Args:
        dosya_yolu: Okunacak JSON dosyasının yolu.

    Returns:
        Taksonomik ağacı temsil eden iç içe sözlük yapısı.

    Raises:
        FileNotFoundError: Belirtilen dosya bulunamazsa fırlatılır.
        json.JSONDecodeError: Dosya geçerli bir JSON değilse fırlatılır.
    """
    yol = Path(dosya_yolu)
    try:
        with yol.open("r", encoding="utf-8") as dosya:
            return json.load(dosya)
    except FileNotFoundError as hata:
        raise FileNotFoundError(
            f"Taksonomik ağaç dosyası bulunamadı: {yol}"
        ) from hata
    except json.JSONDecodeError as hata:
        raise json.JSONDecodeError(
            f"JSON dosyası ayrıştırılamadı ({yol}): {hata.msg}",
            hata.doc,
            hata.pos,
        ) from hata


def csv_yukle(dosya_yolu: str | Path = CSV_YOLU) -> pd.DataFrame:
    """Tür özelliklerini içeren CSV dosyasını UTF-8 ile okuyup DataFrame döndürür.

    Args:
        dosya_yolu: Okunacak CSV dosyasının yolu.

    Returns:
        Türlerin taksonomik ve biyolojik özelliklerini içeren DataFrame.

    Raises:
        FileNotFoundError: Belirtilen CSV dosyası bulunamazsa fırlatılır.
    """
    yol = Path(dosya_yolu)
    try:
        return pd.read_csv(yol, encoding="utf-8")
    except FileNotFoundError as hata:
        raise FileNotFoundError(
            f"Türler CSV dosyası bulunamadı: {yol}"
        ) from hata


def ozellik_sutunlari(df: pd.DataFrame) -> list[str]:
    """Model ve dendrogram için kullanılacak sayısal özellik sütunlarını döndürür.

    Args:
        df: Tür verilerini içeren pandas DataFrame nesnesi.

    Returns:
        'tur_adi', 'bilimsel_ad' ve 'sinif' dışındaki özellik sütunlarının listesi.
    """
    return [sutun for sutun in df.columns if sutun not in _KIMLIK_SUTUNLARI]


def tur_bilgisi_getir(df: pd.DataFrame, tur_adi: str) -> dict[str, Any] | None:
    """Verilen Türkçe tür adı veya bilimsel ada göre büyük/küçük harf duyarsız arama yapar.

    Args:
        df: Tür verilerini içeren pandas DataFrame nesnesi.
        tur_adi: Aranacak türün Türkçe adı veya Latince bilimsel adı.

    Returns:
        Eşleşen ilk türün bilgilerini içeren sözlük; bulunamazsa None.
    """
    if not tur_adi or "tur_adi" not in df.columns:
        return None

    aranan = tur_adi.strip().casefold()
    maske = df["tur_adi"].astype(str).str.strip().str.casefold() == aranan
    if "bilimsel_ad" in df.columns:
        maske = maske | (
            df["bilimsel_ad"].astype(str).str.strip().str.casefold() == aranan
        )
    eslesenler = df[maske]

    if eslesenler.empty:
        return None

    return eslesenler.iloc[0].to_dict()


def pantheria_yukle(dosya_yolu: str | Path = PANTHERIA_YOLU) -> pd.DataFrame:
    """PanTHERIA sekme ayrımlı veri setini okuyup taksonomik açıdan temizler.

    Args:
        dosya_yolu: Okunacak PanTHERIA metin dosyasının yolu.

    Returns:
        Taksonomik sütunlarında eksik değer bulunmayan temizlenmiş DataFrame.

    Raises:
        FileNotFoundError: Belirtilen dosya bulunamazsa fırlatılır.
    """
    yol = Path(dosya_yolu)
    try:
        try:
            df = pd.read_csv(
                yol,
                sep="\t",
                na_values=[-999, -999.0],
                encoding="utf-8",
                low_memory=False,
            )
        except UnicodeDecodeError:
            df = pd.read_csv(
                yol,
                sep="\t",
                na_values=[-999, -999.0],
                encoding="latin1",
                low_memory=False,
            )
    except FileNotFoundError as hata:
        raise FileNotFoundError(
            f"PanTHERIA veri dosyası bulunamadı: {yol}"
        ) from hata

    return df.dropna(subset=_PANTHERIA_TAKSONOMI).reset_index(drop=True)


def pantheria_agac_olustur(
    df: pd.DataFrame, cikti_yolu: str | Path = PANTHERIA_AGAC_YOLU
) -> dict[str, Any]:
    """PanTHERIA DataFrame'inden Memeliler taksonomik ağacı oluşturup JSON kaydeder.

    Hiyerarşi: Memeliler (Mammalia) [Sınıf] -> Takım -> Familya -> Cins -> Tür.

    Args:
        df: Temizlenmiş PanTHERIA DataFrame nesnesi.
        cikti_yolu: Oluşturulacak JSON dosyasının kayıt yolu.

    Returns:
        'isim', 'seviye' ve 'alt_dallar' anahtarlı hiyerarşik ağaç sözlüğü.
    """
    takim_dugumleri: list[dict[str, Any]] = []

    for takim, takim_df in sorted(
        df.groupby("MSW05_Order"), key=lambda x: str(x[0])
    ):
        familya_dugumleri: list[dict[str, Any]] = []
        for familya, familya_df in sorted(
            takim_df.groupby("MSW05_Family"), key=lambda x: str(x[0])
        ):
            cins_dugumleri: list[dict[str, Any]] = []
            for cins, cins_df in sorted(
                familya_df.groupby("MSW05_Genus"), key=lambda x: str(x[0])
            ):
                turler = sorted(cins_df["MSW05_Binomial"].astype(str).unique())
                tur_dugumleri = [
                    {"isim": tur, "seviye": "Tür", "alt_dallar": []}
                    for tur in turler
                ]
                cins_dugumleri.append(
                    {
                        "isim": str(cins),
                        "seviye": "Cins",
                        "alt_dallar": tur_dugumleri,
                    }
                )
            familya_dugumleri.append(
                {
                    "isim": str(familya),
                    "seviye": "Familya",
                    "alt_dallar": cins_dugumleri,
                }
            )
        takim_dugumleri.append(
            {
                "isim": str(takim),
                "seviye": "Takım",
                "alt_dallar": familya_dugumleri,
            }
        )

    agac: dict[str, Any] = {
        "isim": "Memeliler (Mammalia)",
        "seviye": "Sınıf",
        "alt_dallar": takim_dugumleri,
    }

    yol = Path(cikti_yolu)
    yol.parent.mkdir(parents=True, exist_ok=True)
    with yol.open("w", encoding="utf-8") as dosya:
        json.dump(agac, dosya, ensure_ascii=False, indent=2)

    return agac


def pantheria_ozellik_sutunlari(
    df: pd.DataFrame, min_doluluk: float = 0.20
) -> list[str]:
    """En az %20 dolu olan sayısal ekolojik/biyolojik özellik sütunlarını döndürür.

    Args:
        df: PanTHERIA DataFrame nesnesi.
        min_doluluk: Gereken minimum doluluk oranı (0.0 - 1.0).

    Returns:
        Seçilen sayısal özellik sütunlarının adlarını içeren liste.
    """
    secilenler: list[str] = []
    for sutun in df.columns:
        if sutun.startswith("MSW05_"):
            continue
        if pd.api.types.is_numeric_dtype(df[sutun]):
            if float(df[sutun].notna().mean()) >= min_doluluk:
                secilenler.append(sutun)
    return secilenler


def pantheria_tur_bilgisi(
    df: pd.DataFrame, aranan_tur: str
) -> dict[str, Any] | None:
    """MSW05_Binomial sütununda tür arar ve dolu (NaN olmayan) alanları döndürür.

    Args:
        df: PanTHERIA DataFrame nesnesi.
        aranan_tur: Aranacak türün bilimsel (binomial) adı.

    Returns:
        Eşleşen ilk türün NaN olmayan bilgilerini içeren sözlük; yoksa None.
    """
    if not aranan_tur or "MSW05_Binomial" not in df.columns:
        return None

    aranan = aranan_tur.strip().casefold()
    seriler = df["MSW05_Binomial"].astype(str).str.strip().str.casefold()

    eslesenler = df[seriler == aranan]
    if eslesenler.empty:
        eslesenler = df[seriler.str.contains(aranan, regex=False, na=False)]

    if eslesenler.empty:
        return None

    satir = eslesenler.iloc[0].to_dict()
    return {k: v for k, v in satir.items() if pd.notna(v)}
