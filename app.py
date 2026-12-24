"""Memeli Taksonomi ve Veri Analizi Streamlit web arayüzü."""

import html
import json
import time
import urllib.parse
import urllib.request
from typing import Any

import pandas as pd
import requests
import streamlit as st

from src.agac import ortak_ata_ve_mesafe
from src.gorsel import karmasiklik_matrisi_ciz, pantheria_dendrogram_ciz
from src.model import MODELS_DIZINI, PantheriaSiniflandirici
from src.veri import (
    PANTHERIA_AGAC_YOLU,
    agac_yukle,
    pantheria_agac_olustur,
    pantheria_tur_bilgisi,
    pantheria_yukle,
    takim_etiketi,
)

st.set_page_config(
    page_title="Taksonomi ve Veri Analizi",
    layout="wide",
)

_OZEL_CSS = """
<style>
.stDeployButton {
    display: none;
}
[data-testid="stMetric"] {
    background-color: #F4F6F8;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 0.75rem 1rem;
}
[data-testid="stMetricValue"] {
    font-size: 1.35rem;
    color: #1F2933;
}
.stTabs [data-baseweb="tab-list"] {
    gap: 1.25rem;
    border-bottom: 1px solid #E2E8F0;
    padding-bottom: 0.25rem;
}
.stTabs [data-baseweb="tab"] {
    padding: 0.5rem 0.75rem;
    font-weight: 500;
}
.taksonomi-yol-karti {
    background-color: #EEF5FF;
    border: 1px solid #DBEAFE;
    border-left: 4px solid #2563EB;
    border-radius: 10px;
    padding: 0.9rem 1.05rem;
    color: #1E3A8A;
    font-size: 0.95rem;
    font-weight: 500;
    line-height: 1.6;
    white-space: normal;
    word-wrap: break-word;
}
</style>
"""


@st.cache_data
def _verileri_yukle() -> tuple[pd.DataFrame, dict[str, Any]]:
    """PanTHERIA veri setini ve taksonomik ağacı önbellekli olarak yükler."""
    df = pantheria_yukle()
    if PANTHERIA_AGAC_YOLU.exists():
        agac = agac_yukle(PANTHERIA_AGAC_YOLU)
    else:
        agac = pantheria_agac_olustur(df, PANTHERIA_AGAC_YOLU)
    return df, agac


def _ortak_ata_sekmesi(df: pd.DataFrame, agac: dict[str, Any]) -> None:
    """İki memeli türü arasındaki ortak atayı ve taksonomik mesafeyi gösterir."""
    st.caption(
        "İki memeli türü seçerek en yakın ortak atalarını ve taksonomik "
        "ağaç üzerindeki adım mesafelerini görüntüleyebilirsiniz."
    )
    turler = sorted(df["MSW05_Binomial"].astype(str).unique().tolist())

    varsayilan_1 = turler.index("Panthera leo") if "Panthera leo" in turler else 0
    varsayilan_2 = (
        turler.index("Tursiops truncatus")
        if "Tursiops truncatus" in turler
        else min(1, len(turler) - 1)
    )

    kol1, kol2 = st.columns(2)
    with kol1:
        tur1 = st.selectbox("1. Memeli Türü", turler, index=varsayilan_1)
    with kol2:
        tur2 = st.selectbox("2. Memeli Türü", turler, index=varsayilan_2)

    sonuc = ortak_ata_ve_mesafe(agac, tur1, tur2)
    if sonuc is None:
        st.warning("Seçilen türlerden biri taksonomik ağaçta bulunamadı.")
        return

    m1, m2 = st.columns(2)
    with m1:
        st.metric("En Yakın Ortak Ata", takim_etiketi(sonuc["ortak_ata"]))
    with m2:
        st.metric("Taksonomik Adım Mesafesi", sonuc["mesafe"])

    yol1_metin = html.escape(" → ".join(takim_etiketi(ad) for ad in sonuc["yol1"]))
    yol2_metin = html.escape(" → ".join(takim_etiketi(ad) for ad in sonuc["yol2"]))

    y1, y2 = st.columns(2)
    with y1:
        st.markdown(f"**{sonuc['tur1']}** taksonomik yolu")
        st.markdown(
            f'<div class="taksonomi-yol-karti">{yol1_metin}</div>',
            unsafe_allow_html=True,
        )
    with y2:
        st.markdown(f"**{sonuc['tur2']}** taksonomik yolu")
        st.markdown(
            f'<div class="taksonomi-yol-karti">{yol2_metin}</div>',
            unsafe_allow_html=True,
        )


_PANTHERIA_ETIKETLER: dict[str, str] = {
    "MSW05_Order": "Takım",
    "MSW05_Family": "Aile",
    "MSW05_Genus": "Cins",
    "MSW05_Species": "Tür Epiteti",
    "MSW05_Binomial": "Bilimsel Ad",
    "1-1_ActivityCycle": "Aktivite Döngüsü",
    "5-1_AdultBodyMass_g": "Yetişkin Vücut Kütlesi (g)",
    "8-1_AdultForearmLen_mm": "Yetişkin Ön Kol Uzunluğu (mm)",
    "13-1_AdultHeadBodyLen_mm": "Yetişkin Baş-Gövde Uzunluğu (mm)",
    "2-1_AgeatEyeOpening_d": "Göz Açılma Yaşı (gün)",
    "3-1_AgeatFirstBirth_d": "İlk Doğum Yaşı (gün)",
    "18-1_BasalMetRate_mLO2hr": "Bazal Metabolizma Hızı (mL O2/saat)",
    "5-2_BasalMetRateMass_g": "Bazal Metabolizma Vücut Kütlesi (g)",
    "6-1_DietBreadth": "Beslenme Çeşitliliği",
    "7-1_DispersalAge_d": "Dağılma Yaşı (gün)",
    "9-1_GestationLen_d": "Gebelik Süresi (gün)",
    "12-1_HabitatBreadth": "Habitat Çeşitliliği",
    "22-1_HomeRange_km2": "Yaşam Alanı (km²)",
    "22-2_HomeRange_Indiv_km2": "Bireysel Yaşam Alanı (km²)",
    "14-1_InterbirthInterval_d": "Doğumlar Arası Süre (gün)",
    "15-1_LitterSize": "Batın Büyüklüğü (Yavru Sayısı)",
    "16-1_LittersPerYear": "Yıllık Doğum Sayısı",
    "17-1_MaxLongevity_m": "Maksimum Yaşam Süresi (ay)",
    "5-3_NeonateBodyMass_g": "Yenidoğan Vücut Kütlesi (g)",
    "13-2_NeonateHeadBodyLen_mm": "Yenidoğan Baş-Gövde Uzunluğu (mm)",
    "21-1_PopulationDensity_n/km2": "Popülasyon Yoğunluğu (birey/km²)",
    "10-1_PopulationGrpSize": "Popülasyon Grup Büyüklüğü",
    "23-1_SexualMaturityAge_d": "Cinsel Olgunluk Yaşı (gün)",
    "10-2_SocialGrpSize": "Sosyal Grup Büyüklüğü",
    "24-1_TeatNumber": "Meme Sayısı",
    "12-2_Terrestriality": "Karasallık Düzeyi",
    "6-2_TrophicLevel": "Trofik Düzey",
    "25-1_WeaningAge_d": "Sütten Kesme Yaşı (gün)",
    "5-4_WeaningBodyMass_g": "Sütten Kesme Vücut Kütlesi (g)",
    "13-3_WeaningHeadBodyLen_mm": "Sütten Kesme Baş-Gövde Uzunluğu (mm)",
    "References": "Kaynakça",
    "5-5_AdultBodyMass_g_EXT": "Yetişkin Vücut Kütlesi - Ek (g)",
    "16-2_LittersPerYear_EXT": "Yıllık Doğum Sayısı - Ek",
    "5-6_NeonateBodyMass_g_EXT": "Yenidoğan Vücut Kütlesi - Ek (g)",
    "5-7_WeaningBodyMass_g_EXT": "Sütten Kesme Vücut Kütlesi - Ek (g)",
    "26-1_GR_Area_km2": "Coğrafi Yayılış Alanı (km²)",
    "26-2_GR_MaxLat_dd": "Maksimum Enlem (°)",
    "26-3_GR_MinLat_dd": "Minimum Enlem (°)",
    "26-4_GR_MidRangeLat_dd": "Orta Enlem (°)",
    "26-5_GR_MaxLong_dd": "Maksimum Boylam (°)",
    "26-6_GR_MinLong_dd": "Minimum Boylam (°)",
    "26-7_GR_MidRangeLong_dd": "Orta Boylam (°)",
    "27-1_HuPopDen_Min_n/km2": "Min. İnsan Nüfus Yoğunluğu (kişi/km²)",
    "27-2_HuPopDen_Mean_n/km2": "Ort. İnsan Nüfus Yoğunluğu (kişi/km²)",
    "27-3_HuPopDen_5p_n/km2": "%5 İnsan Nüfus Yoğunluğu (kişi/km²)",
    "27-4_HuPopDen_Change": "İnsan Nüfus Yoğunluğu Değişimi",
    "28-1_Precip_Mean_mm": "Ortalama Yağış (mm)",
    "28-2_Temp_Mean_01degC": "Ortalama Sıcaklık (0.1 °C)",
    "30-1_AET_Mean_mm": "Ortalama Gerçek Evapotranspirasyon (mm)",
    "30-2_PET_Mean_mm": "Ortalama Potansiyel Evapotranspirasyon (mm)",
}

_ONE_CIKAN_OZELLIKLER: list[tuple[str, str, str]] = [
    ("5-1_AdultBodyMass_g", "Vücut Kütlesi", "{:,.1f} g"),
    ("9-1_GestationLen_d", "Gebelik Süresi", "{:,.1f} gün"),
    ("17-1_MaxLongevity_m", "Maks. Yaşam Süresi", "{:,.1f} ay"),
    ("15-1_LitterSize", "Batın Büyüklüğü", "{:,.2f} yavru"),
    ("26-4_GR_MidRangeLat_dd", "Orta Enlem", "{:.2f}°"),
    ("26-7_GR_MidRangeLong_dd", "Orta Boylam", "{:.2f}°"),
    ("27-2_HuPopDen_Mean_n/km2", "Ort. İnsan Nüfus Yoğ.", "{:,.2f} /km²"),
    ("26-1_GR_Area_km2", "Yayılış Alanı", "{:,.0f} km²"),
    ("28-1_Precip_Mean_mm", "Ortalama Yağış", "{:,.1f} mm"),
    ("MSW05_Family", "Aile", "{}"),
    ("MSW05_Genus", "Cins", "{}"),
]


def _wikipedia_api_cek(dil: str, baslik: str) -> dict[str, Any] | None:
    """Belirtilen Wikipedia dil sürümünden özet JSON verisini çeker."""
    url = f"https://{dil}.wikipedia.org/api/rest_v1/page/summary/{baslik}"
    istek = urllib.request.Request(
        url, headers={"User-Agent": "TaksonomikAgac/1.0 (educational)"}
    )
    try:
        with urllib.request.urlopen(istek, timeout=4) as yanit:
            return json.loads(yanit.read().decode("utf-8"))
    except Exception:
        return None


def _mymemory_cevir(metin: str) -> str:
    """Metni 450 karakterlik parçalara bölerek MyMemoryTranslator ile çevirir."""
    from deep_translator import MyMemoryTranslator

    cevirmen = MyMemoryTranslator(source="en-GB", target="tr-TR")
    parcalar: list[str] = []
    kalan = metin.strip()
    while kalan:
        if len(kalan) <= 450:
            parcalar.append(kalan)
            break
        kesim = kalan.rfind(". ", 0, 450)
        if kesim == -1:
            kesim = kalan.rfind(" ", 0, 450)
        if kesim <= 0:
            kesim = 450
        else:
            kesim += 1
        parcalar.append(kalan[:kesim].strip())
        kalan = kalan[kesim:].strip()

    cevrilenler = [str(cevirmen.translate(p)).strip() for p in parcalar if p]
    return " ".join(c for c in cevrilenler if c) or metin


def _ingilizce_metni_cevir(metin: str) -> str:
    """İngilizce özeti Google veya MyMemory ile Türkçeye çevirir."""
    from deep_translator import GoogleTranslator

    try:
        ceviri = GoogleTranslator(source="en", target="tr").translate(metin)
        if ceviri and str(ceviri).strip() and str(ceviri).strip() != metin.strip():
            return str(ceviri).strip()
    except Exception:
        pass

    try:
        ceviri = _mymemory_cevir(metin)
        if ceviri and ceviri.strip():
            return ceviri.strip()
    except Exception:
        pass

    return metin


@st.cache_data(ttl=86400)
def _wikipedia_ozeti_getir(tur_adi: str, _surum: int = 2) -> dict[str, str] | None:
    """İngilizce Wikipedia'dan görseli, Türkçe Wikipedia veya çeviriden özeti çeker."""
    if not tur_adi or not tur_adi.strip():
        return None
    baslik = urllib.parse.quote(tur_adi.strip().replace(" ", "_"))

    en_veri = _wikipedia_api_cek("en", baslik)
    tr_veri = _wikipedia_api_cek("tr", baslik)

    gorsel_url = str((en_veri or {}).get("thumbnail", {}).get("source") or "")
    ozet = str((tr_veri or {}).get("extract") or "").strip()

    if not ozet and en_veri:
        en_ozet = str(en_veri.get("extract") or "").strip()
        if en_ozet:
            ozet = _ingilizce_metni_cevir(en_ozet)

    if not gorsel_url and not ozet:
        return None
    return {"gorsel_url": gorsel_url, "ozet": ozet}


_HAYVAN_SESI_ANAHTAR_KELIMELERI = (
    "roar",
    "call",
    "sound",
    "vocalization",
    "howl",
    "growl",
    "bark",
    "song",
    "cry",
)
_KONUSMA_ONEKLERI = ("en-", "de-", "de ", "fr-", "nl-", "tr-", "uk-", "ru-", "es-")
_KONUSMA_KELIMELERI = ("wikipedia", "spoken", "article", "pronunciation", "leeuw")


def _ses_dosyasi_uygun_mu(baslik: str) -> bool:
    """Sesli makale veya telaffuz kaydı olmayan ses dosyalarını ayırır."""
    ad = baslik.casefold()
    if ad.startswith("file:"):
        ad = ad[5:]
    if ad.startswith(_KONUSMA_ONEKLERI):
        return False
    return not any(kelime in ad for kelime in _KONUSMA_KELIMELERI)


@st.cache_data(ttl=86400)
def _wikimedia_ses_url_getir(tur_adi: str, _surum: int = 3) -> str | None:
    """Wikimedia Commons API üzerinden tür için gerçek hayvan sesi URL'si arar."""
    if not tur_adi or not tur_adi.strip():
        return None

    api_url = "https://commons.wikimedia.org/w/api.php"
    parametreler = {
        "action": "query",
        "generator": "search",
        "gsrnamespace": 6,
        "gsrsearch": f"{tur_adi.strip()} filetype:audio",
        "gsrlimit": 15,
        "prop": "imageinfo",
        "iiprop": "url|mime",
        "format": "json",
    }
    basliklar = {"User-Agent": "TaksonomikAgac/1.0 (egitim projesi)"}

    try:
        veri: dict[str, Any] = {}
        for deneme in range(3):
            yanit = requests.get(
                api_url, params=parametreler, headers=basliklar, timeout=8
            )
            yanit.raise_for_status()
            veri = yanit.json()
            if "error" not in veri:
                break
            if deneme < 2:
                time.sleep(0.8 * (deneme + 1))

        sayfalar = veri.get("query", {}).get("pages", {})
        if not sayfalar:
            return None

        sirali_sayfalar = sorted(
            sayfalar.values(), key=lambda x: x.get("index", 0)
        )
        aday_urller: list[tuple[bool, str]] = []
        for sayfa in sirali_sayfalar:
            baslik = str(sayfa.get("title") or "")
            if not _ses_dosyasi_uygun_mu(baslik):
                continue
            bilgiler = sayfa.get("imageinfo") or []
            if not bilgiler:
                continue
            mime = str(bilgiler[0].get("mime") or "").lower()
            url = str(bilgiler[0].get("url") or "")
            if url and (mime.startswith("audio/") or mime == "application/ogg"):
                ad_kucuk = baslik.casefold()
                oncelikli = any(
                    k in ad_kucuk for k in _HAYVAN_SESI_ANAHTAR_KELIMELERI
                )
                aday_urller.append((oncelikli, url))

        for oncelikli, url in aday_urller:
            if oncelikli:
                return url
        if aday_urller:
            return aday_urller[0][1]
    except Exception:
        return None
    return None


def _kart_deger_formatla(anahtar: str, deger: Any, bicim: str) -> str:
    """Bilgi kartı değerini uygun birim (kg/g, yıl/ay) ile biçimlendirir."""
    if not isinstance(deger, (int, float)):
        return str(deger)
    if anahtar == "5-1_AdultBodyMass_g" and deger >= 1000:
        return f"{deger / 1000:,.1f} kg"
    if anahtar == "17-1_MaxLongevity_m" and deger >= 12:
        return f"{deger / 12:,.1f} yıl"
    return bicim.format(deger)


def _tur_detay_paneli(
    df: pd.DataFrame,
    takimlar: list[str],
    key_onek: str,
    kart_sutun_sayisi: int = 3,
    varsayilan_takim_indeks: int = 0,
) -> tuple[str | None, dict[str, Any] | None]:
    """Bir tür için seçici, görsel, özet, ses, bilgi kartları ve teknik tabloyu çizer."""
    kol1, kol2 = st.columns(2)
    with kol1:
        secilen_takim = st.selectbox(
            "Takım Filtresi",
            takimlar,
            index=min(varsayilan_takim_indeks, len(takimlar) - 1),
            format_func=takim_etiketi,
            key=f"{key_onek}_takim",
        )
    takim_turleri = sorted(
        df[df["MSW05_Order"] == secilen_takim]["MSW05_Binomial"]
        .astype(str)
        .unique()
        .tolist()
    )
    with kol2:
        secilen_tur = st.selectbox(
            "Tür Seçiniz", takim_turleri, key=f"{key_onek}_tur"
        )

    bilgi = pantheria_tur_bilgisi(df, secilen_tur)
    if bilgi is None:
        st.warning("Tür bilgisi bulunamadı.")
        return None, None

    wiki = _wikipedia_ozeti_getir(secilen_tur)
    ses_url = _wikimedia_ses_url_getir(secilen_tur)

    if wiki is not None:
        if wiki["gorsel_url"]:
            gorsel_kol, ozet_kol = st.columns([1, 2.5])
            with gorsel_kol:
                st.image(wiki["gorsel_url"], caption=secilen_tur, use_column_width=True)
            with ozet_kol:
                if wiki["ozet"]:
                    st.write(wiki["ozet"])
        elif wiki["ozet"]:
            st.write(wiki["ozet"])

    if ses_url:
        st.audio(ses_url)
        st.caption(f"Ses kaynağı: [{ses_url}]({ses_url})")
    else:
        st.caption("Wikimedia'da ses verisi bulunamadı.")

    kartlar: list[tuple[str, str, str]] = []
    gosterilen_anahtarlar: set[str] = set()
    for anahtar, baslik, bicim in _ONE_CIKAN_OZELLIKLER:
        if anahtar in bilgi:
            metin = _kart_deger_formatla(anahtar, bilgi[anahtar], bicim)
            kartlar.append((anahtar, baslik, metin))
            gosterilen_anahtarlar.add(anahtar)
        if len(kartlar) == 6:
            break

    if kartlar:
        for i in range(0, len(kartlar), kart_sutun_sayisi):
            satir = kartlar[i : i + kart_sutun_sayisi]
            sutunlar = st.columns(len(satir))
            for sutun, (_, baslik, metin) in zip(sutunlar, satir):
                sutun.metric(baslik, metin)

    kalan_ozellikler = [
        {
            "Özellik": _PANTHERIA_ETIKETLER.get(anahtar, anahtar),
            "Değer": (
                takim_etiketi(str(deger))
                if anahtar == "MSW05_Order"
                else str(deger)
            ),
        }
        for anahtar, deger in bilgi.items()
        if anahtar not in gosterilen_anahtarlar
    ]
    if kalan_ozellikler:
        with st.expander("Tüm Teknik Özellikler", expanded=False):
            tablo_df = pd.DataFrame(kalan_ozellikler)
            st.dataframe(tablo_df, use_container_width=True, hide_index=True)

    return secilen_tur, bilgi


def _karsilastirma_tablosu_olustur(
    tur1: str, bilgi1: dict[str, Any], tur2: str, bilgi2: dict[str, Any]
) -> pd.DataFrame:
    """İki türün ortak dolu öne çıkan sayısal özellikleri için karşılaştırma tablosu üretir."""
    satirlar: list[dict[str, str]] = []
    for anahtar, baslik, bicim in _ONE_CIKAN_OZELLIKLER:
        if anahtar in bilgi1 and anahtar in bilgi2:
            v1, v2 = bilgi1[anahtar], bilgi2[anahtar]
            if isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
                satirlar.append(
                    {
                        "Özellik": baslik,
                        tur1: _kart_deger_formatla(anahtar, v1, bicim),
                        tur2: _kart_deger_formatla(anahtar, v2, bicim),
                    }
                )
    return pd.DataFrame(satirlar)


def _tur_katalogu_sekmesi(df: pd.DataFrame) -> None:
    """Takım filtresiyle türlerin biyolojik ve ekolojik özelliklerini listeler."""
    st.caption(
        "Takım filtresiyle bir memeli türü seçip PanTHERIA veri setindeki "
        "dolu biyolojik ve ekolojik özelliklerini inceleyebilirsiniz."
    )
    takimlar = sorted(df["MSW05_Order"].astype(str).unique().tolist())
    karsilastirma_modu = st.toggle("Karşılaştırma Modu", value=False)

    if not karsilastirma_modu:
        _tur_detay_paneli(df, takimlar, key_onek="tekli", kart_sutun_sayisi=3)
        return

    sol, sag = st.columns(2)
    with sol:
        st.subheader("1. Tür")
        tur1, bilgi1 = _tur_detay_paneli(
            df, takimlar, key_onek="kars1", kart_sutun_sayisi=2
        )
    with sag:
        st.subheader("2. Tür")
        varsayilan_2 = takimlar.index("Carnivora") if "Carnivora" in takimlar else 0
        tur2, bilgi2 = _tur_detay_paneli(
            df,
            takimlar,
            key_onek="kars2",
            kart_sutun_sayisi=2,
            varsayilan_takim_indeks=varsayilan_2,
        )

    if tur1 and bilgi1 and tur2 and bilgi2:
        st.divider()
        st.subheader("Öne Çıkan Sayısal Özellikler Karşılaştırması")
        kars_df = _karsilastirma_tablosu_olustur(tur1, bilgi1, tur2, bilgi2)
        if kars_df.empty:
            st.info("İki tür için ortak dolu sayısal özellik bulunamadı.")
        else:
            st.dataframe(kars_df, use_container_width=True, hide_index=True)


def _dendrogram_sekmesi(df: pd.DataFrame) -> None:
    """Seçilen takım için ekolojik özelliklere dayalı dendrogram üretir."""
    st.caption(
        "Seçili takımdaki türlerin sayısal ekolojik özelliklerine göre "
        "hiyerarşik kümeleme dendrogramı oluşturabilirsiniz."
    )
    takimlar = sorted(df["MSW05_Order"].astype(str).unique().tolist())
    secenekler = ["Tümü (Genel Örneklem)"] + takimlar
    varsayilan_indeks = (
        secenekler.index("Carnivora") if "Carnivora" in secenekler else 0
    )

    kol1, kol2 = st.columns(2)
    with kol1:
        secilen_takim = st.selectbox(
            "Takım Seçiniz",
            secenekler,
            index=varsayilan_indeks,
            format_func=lambda x: (
                x if x == "Tümü (Genel Örneklem)" else takim_etiketi(x)
            ),
        )
    with kol2:
        maks_tur = st.slider(
            "Maksimum Tür Sayısı", min_value=10, max_value=50, value=35, step=5
        )

    if st.button("Dendrogram Üret"):
        hedef_takim = (
            None if secilen_takim == "Tümü (Genel Örneklem)" else secilen_takim
        )
        with st.spinner("Dendrogram oluşturuluyor..."):
            gorsel_yolu = pantheria_dendrogram_ciz(
                df,
                takim=hedef_takim,
                maks_tur=maks_tur,
                dosya_yolu="pantheria_dendrogram.png",
            )
        st.image(gorsel_yolu, use_column_width=True)


_CANLI_TAHMIN_OZELLIKLERI: list[str] = [
    "5-1_AdultBodyMass_g",
    "9-1_GestationLen_d",
    "17-1_MaxLongevity_m",
    "15-1_LitterSize",
    "26-4_GR_MidRangeLat_dd",
    "26-7_GR_MidRangeLong_dd",
]


def _canli_tahmin_girdisi_hazirla(
    df: pd.DataFrame,
    ozellikler: list[str],
    kullanici_girdileri: dict[str, float],
) -> dict[str, float]:
    """Eksik özellikleri veri seti medyanlarıyla doldurarak tahmin girdisi üretir."""
    medyanlar = df[ozellikler].median(numeric_only=True).fillna(0.0).to_dict()
    return {
        sutun: float(kullanici_girdileri.get(sutun, medyanlar.get(sutun, 0.0)))
        for sutun in ozellikler
    }


@st.cache_resource
def _pantheria_modeli_egit_ve_kaydet(
    _df: pd.DataFrame, model_tipi: str, min_ornek: int
) -> tuple[PantheriaSiniflandirici, dict[str, Any], str]:
    """Modeli eğitir, önbelleğe alır ve joblib ile models/ klasörüne kaydeder."""
    siniflandirici = PantheriaSiniflandirici(model_tipi=model_tipi)
    sonuc = siniflandirici.egit_ve_degerlendir(
        _df, min_ornek=min_ornek, hedef_sutun="MSW05_Order"
    )
    model_yolu = siniflandirici.kaydet(
        MODELS_DIZINI / f"pantheria_{model_tipi}_min{min_ornek}.joblib"
    )
    return siniflandirici, sonuc, str(model_yolu)


def _model_laboratuvari_sekmesi(df: pd.DataFrame) -> None:
    """Random Forest veya KNN modeli eğiterek performans metriklerini gösterir."""
    st.caption(
        "Ekolojik özelliklerden memeli takımını tahmin eden sınıflandırma "
        "modellerini eğitip performans metriklerini karşılaştırabilirsiniz."
    )

    kol1, kol2 = st.columns(2)
    with kol1:
        model_tipi = st.selectbox(
            "Model Seçiniz",
            options=["rf", "knn"],
            format_func=lambda x: (
                "Random Forest (rf)" if x == "rf" else "K-En Yakın Komşu (knn)"
            ),
        )
    with kol2:
        min_ornek = st.slider(
            "Sınıf Başına En Az Tür Sayısı (min_ornek)",
            min_value=20,
            max_value=200,
            value=50,
            step=10,
        )

    if st.button("Modeli Eğit ve Değerlendir"):
        with st.spinner("Model eğitiliyor ve değerlendiriliyor..."):
            siniflandirici, sonuc, model_yolu = _pantheria_modeli_egit_ve_kaydet(
                df, model_tipi, min_ornek
            )
            model_adi = "Random Forest" if model_tipi == "rf" else "KNN"
            gorsel_sonuc = {
                **sonuc,
                "siniflar": [takim_etiketi(s) for s in sonuc["siniflar"]],
            }
            matris_yolu = karmasiklik_matrisi_ciz(
                gorsel_sonuc,
                model_adi=f"PanTHERIA {model_adi}",
                dosya_yolu="pantheria_karmasiklik_matrisi.png",
            )
            st.session_state["model_lab_sonuc"] = {
                "siniflandirici": siniflandirici,
                "sonuc": sonuc,
                "matris_yolu": matris_yolu,
                "model_yolu": model_yolu,
            }

    kayitli = st.session_state.get("model_lab_sonuc")
    if kayitli is not None:
        sonuc = kayitli["sonuc"]
        st.caption(
            f"Eğitimde kullanılan toplam tür sayısı: {sonuc['kullanilan_tur_sayisi']} | "
            f"Takım sayısı: {len(sonuc['siniflar'])} | "
            f"Kayıtlı model: {kayitli['model_yolu']}"
        )

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Accuracy", f"{sonuc['accuracy']:.4f}")
        m2.metric("Precision", f"{sonuc['precision']:.4f}")
        m3.metric("Recall", f"{sonuc['recall']:.4f}")
        m4.metric("F1 (Macro)", f"{sonuc['f1']:.4f}")
        m5.metric("CV Ort (3-kat)", f"{sonuc['cv_ort']:.4f}")

        st.image(kayitli["matris_yolu"], use_column_width=True)

        siniflandirici = kayitli.get("siniflandirici")
        if siniflandirici is not None:
            with st.expander("Canlı Tahmin Dene", expanded=True):
                st.caption(
                    "Öne çıkan biyolojik ve coğrafi özellikleri girerek seçili "
                    "modelle canlı takım tahmini yapabilirsiniz (diğer özellikler "
                    "veri seti medyanıyla otomatik doldurulur)."
                )
                medyanlar = (
                    df[siniflandirici.ozellikler]
                    .median(numeric_only=True)
                    .fillna(0.0)
                    .to_dict()
                )
                girdi_ozellikleri = [
                    s
                    for s in _CANLI_TAHMIN_OZELLIKLERI
                    if s in siniflandirici.ozellikler
                ]
                kullanici_girdileri: dict[str, float] = {}
                for i in range(0, len(girdi_ozellikleri), 3):
                    satir = girdi_ozellikleri[i : i + 3]
                    sutunlar = st.columns(len(satir))
                    for sutun_widget, sutun_adi in zip(sutunlar, satir):
                        etiket = _PANTHERIA_ETIKETLER.get(sutun_adi, sutun_adi)
                        varsayilan = float(medyanlar.get(sutun_adi, 0.0))
                        kullanici_girdileri[sutun_adi] = sutun_widget.number_input(
                            etiket,
                            value=varsayilan,
                            key=f"canli_tahmin_{sutun_adi}",
                        )

                if st.button("Tahmin Et", key="canli_tahmin_btn"):
                    girdi = _canli_tahmin_girdisi_hazirla(
                        df, siniflandirici.ozellikler, kullanici_girdileri
                    )
                    tahmin_sonuc = siniflandirici.detayli_tahmin_et(girdi, ilk_n=3)
                    tahmin_etiketi = takim_etiketi(tahmin_sonuc["tahmin"])
                    olasilik = tahmin_sonuc["olasilik"]
                    if olasilik is not None:
                        st.success(
                            f"**Tahmin Edilen Takım:** {tahmin_etiketi} "
                            f"(Olasılık: %{olasilik * 100:.1f})"
                        )
                    else:
                        st.success(f"**Tahmin Edilen Takım:** {tahmin_etiketi}")

                    if tahmin_sonuc["en_olasi_siniflar"]:
                        st.markdown("**En Olası İlk 3 Takım**")
                        for sinif_adi, oran in tahmin_sonuc["en_olasi_siniflar"]:
                            st.write(
                                f"{takim_etiketi(sinif_adi)} — **%{oran * 100:.1f}**"
                            )
                            st.progress(min(max(float(oran), 0.0), 1.0))


def main() -> None:
    """Streamlit uygulamasının ana giriş noktası."""
    st.markdown(_OZEL_CSS, unsafe_allow_html=True)

    st.title("Taksonomi ve Veri Analizi")
    st.caption(
        "PanTHERIA memeli veri seti (5.416 tür) üzerinde ağaç analizi, "
        "özellik inceleme ve sınıflandırma"
    )

    with st.expander("Bu uygulama nedir, nasıl kullanılır?", expanded=False):
        st.markdown(
            """
            - **Ortak Ata:** İki memeli türünü seçerek en yakın ortak atalarını ve aralarındaki taksonomik adım mesafesini hesaplar.
            - **Tür Kataloğu:** Takım filtresi kullanarak türlerin PanTHERIA veri setindeki biyolojik ve ekolojik kayıtlarını listeler.
            - **Dendrogram:** Seçilen takımdaki türlerin sayısal özelliklerine göre hiyerarşik benzerlik ağacı çizer.
            - **Modeller:** Random Forest ve KNN algoritmalarını eğiterek doğruluk metriklerini ve karmaşıklık matrisini sunar.
            """
        )

    df, agac = _verileri_yukle()

    with st.sidebar:
        st.subheader("Proje Hakkında")
        st.info(
            "**Veri Kaynağı:** PanTHERIA memeli veri seti "
            "(görsel ve ses için Wikipedia & Wikimedia Commons)\n\n"
            "**Kullanılan Yöntemler:** Random Forest, KNN, "
            "Ward Hiyerarşik Kümeleme (Dendrogram)\n\n"
            "**Ortak Ata Mantığı:** Ağaç üzerinde özyinelemeli yol çıkarma ile "
            "en yakın ortak ata ve taksonomik adım mesafesi hesabı"
        )

    sekme1, sekme2, sekme3, sekme4 = st.tabs(
        ["Ortak Ata", "Tür Kataloğu", "Dendrogram", "Modeller"]
    )

    with sekme1:
        _ortak_ata_sekmesi(df, agac)
    with sekme2:
        _tur_katalogu_sekmesi(df)
    with sekme3:
        _dendrogram_sekmesi(df)
    with sekme4:
        _model_laboratuvari_sekmesi(df)


if __name__ == "__main__":
    main()
