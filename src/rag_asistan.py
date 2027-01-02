"""PanTHERIA veri seti üzerinde mini-RAG ve Gemini tabanlı AI asistan modülü."""

import os
import re
from typing import Any

import pandas as pd

from src.veri import TAKIM_TR_SOZLUK, pantheria_tur_bilgisi, takim_etiketi

MODEL_ADI = "gemini-2.5-flash"

SISTEM_TALIMATI = (
    "Sen 'Taksonomi ve Veri Analizi' uygulamasının yapay zeka asistanısın. "
    "Kullanıcının sorularını yalnızca sana sağlanan PanTHERIA veri seti bağlamına "
    "dayanarak, doğal, anlaşılır ve bilimsel bir Türkçeyle yanıtla. Bağlamda olmayan "
    "sayısal bir değeri kesinlikle uydurma; veri setinde eksikse bunu açıkça belirt. "
    "Karşılaştırma sorularında (ör. aslan ile çita) verilen iki türün sayısal "
    "özelliklerini net bir şekilde kıyasla."
)

TURKCE_TUR_SOZLUK: dict[str, str] = {
    "afrika savan fili": "Loxodonta africana",
    "afalina yunusu": "Tursiops truncatus",
    "mavi balina": "Balaenoptera musculus",
    "kutup ayısı": "Ursus maritimus",
    "boz ayı": "Ursus arctos",
    "su samuru": "Lutra lutra",
    "su aygırı": "Hippopotamus amphibius",
    "kar leoparı": "Uncia uncia",
    "kızıl geyik": "Cervus elaphus",
    "ev kedisi": "Felis catus",
    "aslan": "Panthera leo",
    "kaplan": "Panthera tigris",
    "leopar": "Panthera pardus",
    "jaguar": "Panthera onca",
    "çita": "Acinonyx jubatus",
    "puma": "Puma concolor",
    "vaşak": "Lynx lynx",
    "kurt": "Canis lupus",
    "tilki": "Vulpes vulpes",
    "çakal": "Canis aureus",
    "sırtlan": "Crocuta crocuta",
    "ayı": "Ursus arctos",
    "yunus": "Tursiops truncatus",
    "balina": "Balaenoptera musculus",
    "orka": "Orcinus orca",
    "fok": "Phoca vitulina",
    "fil": "Loxodonta africana",
    "zürafa": "Giraffa camelopardalis",
    "zebra": "Equus burchellii",
    "gergedan": "Ceratotherium simum",
    "geyik": "Cervus elaphus",
    "şempanze": "Pan troglodytes",
    "goril": "Gorilla gorilla",
    "orangutan": "Pongo pygmaeus",
    "insan": "Homo sapiens",
    "ornitorenk": "Ornithorhynchus anatinus",
    "kanguru": "Macropus rufus",
    "koala": "Phascolarctos cinereus",
    "yarasa": "Rhinolophus ferrumequinum",
    "kirpi": "Erinaceus europaeus",
    "kunduz": "Castor fiber",
    "sincap": "Sciurus vulgaris",
    "tavşan": "Oryctolagus cuniculus",
    "fare": "Mus musculus",
    "sıçan": "Rattus norvegicus",
    "porsuk": "Meles meles",
    "kedi": "Felis catus",
    "köpek": "Canis lupus",
}

_OZET_ISTATISTIK_SUTUNLARI: list[tuple[str, str, str]] = [
    ("5-1_AdultBodyMass_g", "Yetişkin Vücut Kütlesi", "g"),
    ("9-1_GestationLen_d", "Gebelik Süresi", "gün"),
    ("17-1_MaxLongevity_m", "Maksimum Yaşam Süresi", "ay"),
    ("15-1_LitterSize", "Batın Büyüklüğü", "yavru"),
]

_ORNEK_TURLER: list[str] = [
    "Panthera leo (Aslan)",
    "Acinonyx jubatus (Çita)",
    "Tursiops truncatus (Afalina Yunusu)",
    "Canis lupus (Kurt)",
    "Loxodonta africana (Afrika Savan Fili)",
    "Balaenoptera musculus (Mavi Balina)",
    "Ornithorhynchus anatinus (Ornitorenk)",
]


def _kucult(metin: str) -> str:
    """Türkçe I/İ duyarlı küçük harfe çevirme."""
    return metin.replace("İ", "i").replace("I", "ı").casefold().strip()


def _kelime_var_mi(metin_kucuk: str, ifade_kucuk: str) -> bool:
    """İfadenin metinde bağımsız kelime/öbek (veya Türkçe ekli hali) olarak geçip geçmediğini kontrol eder."""
    desen = rf"(?<!\w){re.escape(ifade_kucuk)}(?:\w{{0,6}})(?!\w)"
    return re.search(desen, metin_kucuk) is not None


def api_anahtari_al() -> str | None:
    """GEMINI_API_KEY değerini önce st.secrets, sonra ortam değişkenlerinden güvenli okur."""
    try:
        import streamlit as st

        anahtar = st.secrets.get("GEMINI_API_KEY")
        if anahtar and str(anahtar).strip():
            return str(anahtar).strip()
    except Exception:
        pass

    ortam = os.getenv("GEMINI_API_KEY")
    if ortam and ortam.strip():
        return ortam.strip()
    return None


def sorudan_turleri_bul(
    soru: str, df: pd.DataFrame, maks_tur: int = 4
) -> list[str]:
    """Soruda geçen Latince veya Türkçe memeli türlerini DataFrame'de tespit eder."""
    if not soru or "MSW05_Binomial" not in df.columns:
        return []

    soru_kucuk = _kucult(soru)
    bulunanlar: list[str] = []
    gorulenler: set[str] = set()

    def _ekle(binomial: str) -> None:
        if binomial not in gorulenler and len(bulunanlar) < maks_tur:
            gorulenler.add(binomial)
            bulunanlar.append(binomial)

    # 1. Türkçe yaygın adlar (uzun ifadeler önce taranır)
    mevcut_turler = {
        str(t).strip().casefold(): str(t).strip()
        for t in df["MSW05_Binomial"].dropna().unique()
    }
    for tr_ad, binomial in sorted(
        TURKCE_TUR_SOZLUK.items(), key=lambda x: len(x[0]), reverse=True
    ):
        tr_kucuk = _kucult(tr_ad)
        if _kelime_var_mi(soru_kucuk, tr_kucuk) and binomial.casefold() in mevcut_turler:
            _ekle(mevcut_turler[binomial.casefold()])

    # 2. Doğrudan Latince ikili ad (binomial) eşleşmesi
    for bin_kucuk, bin_orijinal in mevcut_turler.items():
        if bin_kucuk in soru_kucuk:
            _ekle(bin_orijinal)
            if len(bulunanlar) >= maks_tur:
                break

    return bulunanlar


def sorudan_takimlari_bul(soru: str) -> list[str]:
    """Soruda geçen Latince veya Türkçe memeli takımlarını tespit eder."""
    if not soru:
        return []

    soru_kucuk = _kucult(soru)
    bulunanlar: list[str] = []

    for latince, turkce in TAKIM_TR_SOZLUK.items():
        lat_kucuk = _kucult(latince)
        tr_kucuk = _kucult(turkce)
        if _kelime_var_mi(soru_kucuk, lat_kucuk) or _kelime_var_mi(
            soru_kucuk, tr_kucuk
        ):
            if latince not in bulunanlar:
                bulunanlar.append(latince)

    return bulunanlar


def _tur_baglami_olustur(
    bilgi: dict[str, Any], etiketler: dict[str, str] | None = None
) -> str:
    """Bir türün dolu PanTHERIA özelliklerini okunabilir metin bloğuna çevirir."""
    ad = str(bilgi.get("MSW05_Binomial", "Bilinmeyen Tür"))
    satirlar = [f"### Tür: {ad}"]
    for anahtar, deger in bilgi.items():
        if anahtar == "References":
            continue
        etiket = (etiketler or {}).get(anahtar, anahtar)
        if anahtar == "MSW05_Order":
            deger_metin = takim_etiketi(str(deger))
        else:
            deger_metin = str(deger)
        satirlar.append(f"- {etiket}: {deger_metin}")
    return "\n".join(satirlar)


def _takim_ozeti_olustur(df: pd.DataFrame, takim: str) -> str:
    """Verilen memeli takımına ait özet istatistik bloğunu oluşturur."""
    alt_df = df[df["MSW05_Order"] == takim]
    if alt_df.empty:
        return ""

    satirlar = [
        f"### Takım Özeti: {takim_etiketi(takim)}",
        f"- Toplam Tür Sayısı: {alt_df['MSW05_Binomial'].nunique()}",
        f"- Aile Sayısı: {alt_df['MSW05_Family'].nunique()}",
        f"- Cins Sayısı: {alt_df['MSW05_Genus'].nunique()}",
    ]
    for sutun, ad, birim in _OZET_ISTATISTIK_SUTUNLARI:
        if sutun in alt_df.columns:
            seri = alt_df[sutun].dropna()
            if not seri.empty:
                satirlar.append(
                    f"- {ad} ({len(seri)} kayıt): "
                    f"medyan = {seri.median():.2f} {birim}, "
                    f"ortalama = {seri.mean():.2f} {birim}"
                )
    ornekler = sorted(alt_df["MSW05_Binomial"].astype(str).unique().tolist())[:5]
    if ornekler:
        satirlar.append(f"- Örnek Türler: {', '.join(ornekler)}")
    return "\n".join(satirlar)


def _genel_ozet_olustur(df: pd.DataFrame) -> str:
    """Soru genel olduğunda PanTHERIA veri seti özet istatistiklerini döndürür."""
    satirlar = [
        "### PanTHERIA Veri Seti Genel Özeti",
        f"- Toplam Memeli Türü: {len(df)}",
        f"- Toplam Takım Sayısı: {df['MSW05_Order'].nunique()}",
        f"- Toplam Aile Sayısı: {df['MSW05_Family'].nunique()}",
        f"- Toplam Cins Sayısı: {df['MSW05_Genus'].nunique()}",
        "- Takımlara Göre Tür Sayıları (azalan sırada):",
    ]
    for takim, adet in df["MSW05_Order"].value_counts().items():
        satirlar.append(f"  - {takim_etiketi(str(takim))}: {int(adet)} tür")
    satirlar.append(f"- Bilinen Bazı Örnek Türler: {', '.join(_ORNEK_TURLER)}")
    return "\n".join(satirlar)


def baglam_olustur(
    soru: str,
    df: pd.DataFrame,
    etiketler: dict[str, str] | None = None,
) -> tuple[str, list[str], list[str]]:
    """Kullanıcı sorusuna göre PanTHERIA veri setinden ilgili bağlamı getirir.

    Returns:
        (baglam_metni, eslesen_turler, eslesen_takimlar) demeti.
    """
    eslesen_turler = sorudan_turleri_bul(soru, df)
    eslesen_takimlar = sorudan_takimlari_bul(soru)
    bloklar: list[str] = []

    for tur in eslesen_turler:
        bilgi = pantheria_tur_bilgisi(df, tur)
        if bilgi is not None:
            bloklar.append(_tur_baglami_olustur(bilgi, etiketler))

    for takim in eslesen_takimlar:
        ozet = _takim_ozeti_olustur(df, takim)
        if ozet:
            bloklar.append(ozet)

    if not bloklar:
        bloklar.append(_genel_ozet_olustur(df))

    return "\n\n".join(bloklar), eslesen_turler, eslesen_takimlar


def yanit_uret(
    soru: str,
    baglam: str,
    api_key: str,
    model_adi: str = MODEL_ADI,
) -> tuple[str | None, str | None]:
    """Gemini API kullanarak yalnızca verilen PanTHERIA bağlamına dayalı yanıt üretir.

    Returns:
        (yanit_metni, hata_mesaji) demeti.
    """
    try:
        from google import genai
        from google.genai import types

        istemci = genai.Client(api_key=api_key)
        icerik = (
            "Aşağıdaki PanTHERIA veri seti bağlamını kullanarak kullanıcının "
            "sorusunu yanıtla.\n\n"
            f"=== PANTHERIA BAĞLAMI ===\n{baglam}\n\n"
            f"=== KULLANICI SORUSU ===\n{soru}"
        )
        yanit = istemci.models.generate_content(
            model=model_adi,
            contents=icerik,
            config=types.GenerateContentConfig(
                system_instruction=SISTEM_TALIMATI,
                temperature=0.2,
            ),
        )
        metin = (getattr(yanit, "text", None) or "").strip()
        if not metin:
            return None, "Modelden boş bir yanıt alındı. Lütfen tekrar deneyin."
        return metin, None
    except Exception as hata:
        return None, f"AI servisinden yanıt alınamadı: {hata}"
