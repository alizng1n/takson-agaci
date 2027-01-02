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
from src.rag_asistan import api_anahtari_al, baglam_olustur, yanit_uret
from src.veri import (
    PANTHERIA_AGAC_YOLU,
    PROJE_KOK,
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
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    color: #0F172A;
    background-color: #F6F8FA;
}

/* Gereksiz Streamlit chrome ogelerini gizle ve ust boslugu azalt */
.stDeployButton,
footer,
#MainMenu,
[data-testid="stFooter"],
[data-testid="stStatusWidget"] {
    display: none !important;
    visibility: hidden !important;
}
header[data-testid="stHeader"] {
    background: transparent !important;
    height: 2.25rem;
}
.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1280px;
}

/* Sol panel */
section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.75rem !important;
}

/* Hero Banner */
.hero-banner {
    background: linear-gradient(135deg, #0F766E 0%, #115E59 55%, #134E4A 100%);
    border-radius: 18px;
    padding: 1.75rem 2.1rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 10px 25px -5px rgba(15, 118, 110, 0.22), 0 4px 10px -4px rgba(15, 23, 42, 0.08);
    color: #FFFFFF;
    position: relative;
    overflow: hidden;
}
.hero-banner::after {
    content: "";
    position: absolute;
    top: -40%;
    right: -8%;
    width: 300px;
    height: 300px;
    background: radial-gradient(circle, rgba(255,255,255,0.14) 0%, rgba(255,255,255,0) 70%);
    border-radius: 50%;
    pointer-events: none;
}
.hero-ust-etiket {
    display: inline-block;
    background: rgba(255, 255, 255, 0.16);
    border: 1px solid rgba(255, 255, 255, 0.26);
    border-radius: 999px;
    padding: 0.22rem 0.78rem;
    font-size: 0.76rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 0.65rem;
}
.hero-baslik {
    margin: 0;
    font-size: 2rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.2;
    color: #FFFFFF;
}
.hero-alt {
    margin: 0.45rem 0 0 0;
    font-size: 0.96rem;
    color: rgba(240, 253, 250, 0.9);
    font-weight: 400;
}

/* Modern pill sekmeler */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 0.35rem;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    margin-bottom: 1.15rem;
}
.stTabs [data-baseweb="tab-highlight"] {
    display: none !important;
}
.stTabs [data-baseweb="tab-border"] {
    display: none !important;
}
.stTabs [data-baseweb="tab"] {
    height: auto;
    padding: 0.55rem 1.15rem;
    border-radius: 10px;
    font-weight: 500;
    font-size: 0.92rem;
    color: #475569;
    background-color: transparent;
    border: none;
    transition: all 0.18s ease-in-out;
}
.stTabs [data-baseweb="tab"]:hover {
    background-color: #F0FDFA;
    color: #0F766E;
}
.stTabs [data-baseweb="tab"][aria-selected="true"] {
    background-color: #0F766E !important;
    color: #FFFFFF !important;
    font-weight: 600;
    box-shadow: 0 4px 12px rgba(15, 118, 110, 0.25);
}

/* Modern metrik kartlari */
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 1rem 1.15rem;
    box-shadow: 0 4px 14px -2px rgba(15, 23, 42, 0.06), 0 1px 3px rgba(15, 23, 42, 0.04);
    transition: transform 0.18s ease, box-shadow 0.18s ease;
}
[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px -4px rgba(15, 23, 42, 0.1);
}
[data-testid="stMetricLabel"] {
    font-size: 0.82rem;
    font-weight: 600;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.03em;
}
[data-testid="stMetricValue"] {
    font-size: 1.45rem;
    font-weight: 700;
    color: #0F172A;
    margin-top: 0.15rem;
}

/* Kenarlikli container kartlari */
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0 !important;
    border-radius: 14px !important;
    padding: 1.1rem 1.25rem !important;
    box-shadow: 0 4px 14px -2px rgba(15, 23, 42, 0.05), 0 1px 2px rgba(15, 23, 42, 0.03);
}

/* Butonlar */
.stButton > button {
    background-color: #0F766E;
    color: #FFFFFF;
    border: 1px solid #0F766E;
    border-radius: 10px;
    padding: 0.52rem 1.2rem;
    font-weight: 600;
    font-size: 0.92rem;
    box-shadow: 0 2px 8px rgba(15, 118, 110, 0.2);
    transition: all 0.18s ease-in-out;
}
.stButton > button:hover {
    background-color: #115E59;
    border-color: #115E59;
    color: #FFFFFF;
    transform: translateY(-1px);
    box-shadow: 0 6px 16px rgba(15, 118, 110, 0.28);
}
.stButton > button:active {
    transform: translateY(0);
}
.stButton > button:focus:not(:active) {
    border-color: #0F766E;
    color: #FFFFFF;
    box-shadow: 0 0 0 3px rgba(15, 118, 110, 0.22);
}

/* Expander kartlari */
[data-testid="stExpander"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    overflow: hidden;
}
[data-testid="stExpander"] summary {
    font-weight: 600;
    color: #0F172A;
}

/* Gorsel yumusak kose ve golge */
[data-testid="stImage"] img {
    border-radius: 14px;
    box-shadow: 0 6px 18px -4px rgba(15, 23, 42, 0.12);
    border: 1px solid #E2E8F0;
}

/* Tablo kenarlik */
[data-testid="stDataFrame"] {
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    overflow: hidden;
}

/* Taksonomik yol rozetleri (badge/pill) */
.taksonomi-yol-karti {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 4px solid #0F766E;
    border-radius: 14px;
    padding: 1rem 1.1rem;
    box-shadow: 0 4px 12px -2px rgba(15, 23, 42, 0.05);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem;
    line-height: 1.5;
}
.taksonomi-rozet {
    display: inline-block;
    background-color: #F0FDFA;
    border: 1px solid #99F6E4;
    color: #115E59;
    padding: 0.28rem 0.72rem;
    border-radius: 999px;
    font-size: 0.85rem;
    font-weight: 600;
}
.taksonomi-rozet-kok {
    background-color: #EEF2FF;
    border-color: #C7D2FE;
    color: #3730A3;
}
.taksonomi-rozet-tur {
    background-color: #0F766E;
    border-color: #0F766E;
    color: #FFFFFF;
}
.taksonomi-ok {
    color: #94A3B8;
    font-weight: 700;
    font-size: 0.95rem;
}

/* Wikipedia okuma karti */
.wiki-ozet-karti {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 4px solid #0F766E;
    border-radius: 14px;
    padding: 1rem 1.25rem;
    color: #1E293B;
    font-size: 0.95rem;
    line-height: 1.65;
    box-shadow: 0 4px 12px -2px rgba(15, 23, 42, 0.05);
    margin-bottom: 0.75rem;
}

/* Canli tahmin sonuc karti */
.sonuc-karti {
    background: linear-gradient(135deg, #F0FDFA 0%, #FFFFFF 100%);
    border: 1px solid #5EEAD4;
    border-left: 5px solid #0F766E;
    border-radius: 14px;
    padding: 1.1rem 1.35rem;
    margin-top: 0.85rem;
    margin-bottom: 0.85rem;
    box-shadow: 0 6px 18px -4px rgba(15, 118, 110, 0.14);
}
.sonuc-etiket {
    font-size: 0.78rem;
    font-weight: 700;
    color: #0F766E;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.25rem;
}
.sonuc-deger {
    font-size: 1.45rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0;
}
.sonuc-olasilik {
    display: inline-block;
    margin-top: 0.35rem;
    background-color: #0F766E;
    color: #FFFFFF;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    font-size: 0.84rem;
    font-weight: 600;
}

/* Ilerleme cubugu vurgu rengi */
[data-testid="stProgress"] > div > div > div > div {
    background-color: #0F766E;
    border-radius: 999px;
}

/* Sidebar bilgi karti */
.sidebar-bilgi-karti {
    background-color: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-top: 3px solid #0F766E;
    border-radius: 12px;
    padding: 0.95rem 1.05rem;
    font-size: 0.88rem;
    line-height: 1.55;
    color: #334155;
}
.sidebar-bilgi-karti p {
    margin: 0 0 0.65rem 0;
}
.sidebar-bilgi-karti p:last-child {
    margin-bottom: 0;
}

/* AI Asistan: modern sohbet (ChatGPT / Claude tarzi) */
[data-testid="stChatMessageAvatarAssistant"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 50% !important;
    width: 2.35rem !important;
    height: 2.35rem !important;
    min-width: 2.35rem !important;
    padding: 2px !important;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.08);
    overflow: hidden;
}
[data-testid="stChatMessageAvatarAssistant"] img {
    width: 100% !important;
    height: 100% !important;
    object-fit: contain !important;
    border-radius: 50% !important;
    border: none !important;
    box-shadow: none !important;
    padding: 2px !important;
    background-color: #FFFFFF !important;
}
[data-testid="stChatMessage"] {
    display: flex !important;
    align-items: flex-start !important;
    width: fit-content !important;
    max-width: 75% !important;
    padding: 0.25rem 0 !important;
    gap: 0.65rem !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
    margin-bottom: 0.45rem !important;
}
[data-testid="stChatMessage"] [data-testid="stChatMessageContent"] {
    flex: 0 1 auto !important;
    width: fit-content !important;
    min-width: 0 !important;
    margin: 0 !important;
    background-color: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 16px 16px 16px 4px !important;
    padding: 12px 16px !important;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.06) !important;
    color: #1E293B !important;
    line-height: 1.6 !important;
}
[data-testid="stChatMessage"] [data-testid="stVerticalBlockBorderWrapper"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    border-radius: 0 !important;
}
[data-testid="stChatMessage"] [data-testid="stExpander"] {
    margin-top: 0.55rem !important;
    border-radius: 10px !important;
    box-shadow: none !important;
    background-color: #F8FAFC !important;
    border: 1px solid #E2E8F0 !important;
    font-size: 0.86rem;
}
[data-testid="stChatMessage"] [data-testid="stExpander"] summary {
    padding: 0.35rem 0.65rem !important;
    font-size: 0.84rem !important;
    color: #475569 !important;
}
[data-testid="stChatInput"] {
    border-radius: 14px !important;
    border: 1px solid #CBD5E1 !important;
    background-color: #FFFFFF !important;
    box-shadow: 0 4px 14px -2px rgba(15, 23, 42, 0.08) !important;
    transition: border-color 0.18s ease, box-shadow 0.18s ease;
    margin-top: 0.5rem;
}
[data-testid="stChatInput"]:focus-within {
    border-color: #0F766E !important;
    box-shadow: 0 0 0 3px rgba(15, 118, 110, 0.18), 0 4px 14px -2px rgba(15, 23, 42, 0.08) !important;
}
[data-testid="stChatInput"] textarea {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}
/* Kullanici mesaji (ozel HTML balon): tam saga yasli, yazi boyu kadar genis */
.kullanici-satir {
    display: flex;
    justify-content: flex-end;
    align-items: flex-start;
    gap: 0.6rem;
    width: 100%;
    margin: 0.35rem 0 0.6rem 0;
}
.kullanici-balon {
    width: fit-content;
    max-width: 75%;
    background-color: #0F766E;
    color: #FFFFFF;
    border-radius: 18px 18px 4px 18px;
    padding: 0.6rem 1rem;
    font-size: 0.95rem;
    line-height: 1.5;
    box-shadow: 0 2px 8px rgba(15, 118, 110, 0.22);
    word-wrap: break-word;
}
.kullanici-ikon {
    flex: 0 0 auto;
    width: 2rem;
    height: 2rem;
    border-radius: 50%;
    background-color: #F87171;
    display: flex;
    align-items: center;
    justify-content: center;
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


def _taksonomi_yol_html(yol: list[str]) -> str:
    """Taksonomik yolu oklarla ayrılmış renkli rozetler (badge/pill) olarak üretir."""
    parcalar: list[str] = []
    son_indeks = len(yol) - 1
    for i, ad in enumerate(yol):
        etiket = html.escape(takim_etiketi(ad))
        if i == 0:
            sinif = "taksonomi-rozet taksonomi-rozet-kok"
        elif i == son_indeks:
            sinif = "taksonomi-rozet taksonomi-rozet-tur"
        else:
            sinif = "taksonomi-rozet"
        parcalar.append(f'<span class="{sinif}">{etiket}</span>')
    return (
        '<div class="taksonomi-yol-karti">'
        + '<span class="taksonomi-ok">→</span>'.join(parcalar)
        + "</div>"
    )


def _ortak_ata_sekmesi(df: pd.DataFrame, agac: dict[str, Any]) -> None:
    """İki memeli türü arasındaki ortak atayı ve taksonomik mesafeyi gösterir."""
    turler = sorted(df["MSW05_Binomial"].astype(str).unique().tolist())

    varsayilan_1 = turler.index("Panthera leo") if "Panthera leo" in turler else 0
    varsayilan_2 = (
        turler.index("Tursiops truncatus")
        if "Tursiops truncatus" in turler
        else min(1, len(turler) - 1)
    )

    with st.container(border=True):
        st.caption(
            "İki memeli türü seçerek en yakın ortak atalarını ve taksonomik "
            "ağaç üzerindeki adım mesafelerini görüntüleyebilirsiniz."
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

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    m1, m2 = st.columns(2)
    with m1:
        st.metric("En Yakın Ortak Ata", takim_etiketi(sonuc["ortak_ata"]))
    with m2:
        st.metric("Taksonomik Adım Mesafesi", sonuc["mesafe"])

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    y1, y2 = st.columns(2)
    with y1:
        st.markdown(f"**{sonuc['tur1']}** taksonomik yolu")
        st.markdown(_taksonomi_yol_html(sonuc["yol1"]), unsafe_allow_html=True)
    with y2:
        st.markdown(f"**{sonuc['tur2']}** taksonomik yolu")
        st.markdown(_taksonomi_yol_html(sonuc["yol2"]), unsafe_allow_html=True)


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
            gorsel_kol, ozet_kol = st.columns([1, 2.3])
            with gorsel_kol:
                st.image(wiki["gorsel_url"], caption=secilen_tur, use_column_width=True)
            with ozet_kol:
                if wiki["ozet"]:
                    ozet_guvenli = html.escape(wiki["ozet"])
                    st.markdown(
                        f'<div class="wiki-ozet-karti">{ozet_guvenli}</div>',
                        unsafe_allow_html=True,
                    )
                if ses_url:
                    st.audio(ses_url)
                    st.caption(f"Ses kaynağı: [{ses_url}]({ses_url})")
                else:
                    st.caption("Wikimedia'da ses verisi bulunamadı.")
        else:
            if wiki["ozet"]:
                ozet_guvenli = html.escape(wiki["ozet"])
                st.markdown(
                    f'<div class="wiki-ozet-karti">{ozet_guvenli}</div>',
                    unsafe_allow_html=True,
                )
            if ses_url:
                st.audio(ses_url)
                st.caption(f"Ses kaynağı: [{ses_url}]({ses_url})")
            else:
                st.caption("Wikimedia'da ses verisi bulunamadı.")
    else:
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
        st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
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
    takimlar = sorted(df["MSW05_Order"].astype(str).unique().tolist())
    secenekler = ["Tümü (Genel Örneklem)"] + takimlar
    varsayilan_indeks = (
        secenekler.index("Carnivora") if "Carnivora" in secenekler else 0
    )

    with st.container(border=True):
        st.caption(
            "Seçili takımdaki türlerin sayısal ekolojik özelliklerine göre "
            "hiyerarşik kümeleme dendrogramı oluşturabilirsiniz."
        )
        kol1, kol2, kol3 = st.columns([2.2, 2.2, 1.1])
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
        with kol3:
            st.markdown("<div style='height:1.65rem'></div>", unsafe_allow_html=True)
            uret_tiklandi = st.button("Dendrogram Üret", use_container_width=True)

    if uret_tiklandi:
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
        st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.image(gorsel_yolu, use_column_width=True)


_CANLI_TAHMIN_OZELLIKLERI: list[str] = [
    "5-1_AdultBodyMass_g",
    "9-1_GestationLen_d",
    "17-1_MaxLongevity_m",
    "15-1_LitterSize",
    "1-1_ActivityCycle",
]

_AKTIVITE_DONGUSU_ETIKETLER: dict[int, str] = {
    1: "1: Gececil",
    2: "2: Karışık/Alacakaranlık",
    3: "3: Gündüzcül",
}

_HAZIR_SENARYOLAR: dict[str, dict[str, float | int]] = {
    "Yarasa - Chiroptera": {
        "5-1_AdultBodyMass_g": 14.3,
        "9-1_GestationLen_d": 108.0,
        "17-1_MaxLongevity_m": 144.0,
        "15-1_LitterSize": 1.0,
        "1-1_ActivityCycle": 1,
    },
    "Etçil - Carnivora": {
        "5-1_AdultBodyMass_g": 3592.3,
        "9-1_GestationLen_d": 70.0,
        "17-1_MaxLongevity_m": 212.0,
        "15-1_LitterSize": 2.35,
        "1-1_ActivityCycle": 2,
    },
    "Kemirgen - Rodentia": {
        "5-1_AdultBodyMass_g": 77.0,
        "9-1_GestationLen_d": 29.0,
        "17-1_MaxLongevity_m": 60.0,
        "15-1_LitterSize": 3.28,
        "1-1_ActivityCycle": 1,
    },
    "Balina/Yunus - Cetacea": {
        "5-1_AdultBodyMass_g": 334270.3,
        "9-1_GestationLen_d": 355.9,
        "17-1_MaxLongevity_m": 462.0,
        "15-1_LitterSize": 1.0,
        "1-1_ActivityCycle": 2,
    },
}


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
    with st.container(border=True):
        st.caption(
            "Ekolojik özelliklerden memeli takımını tahmin eden sınıflandırma "
            "modellerini eğitip performans metriklerini karşılaştırabilirsiniz."
        )
        kol1, kol2, kol3 = st.columns([2.2, 2.2, 1.3])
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
        with kol3:
            st.markdown("<div style='height:1.65rem'></div>", unsafe_allow_html=True)
            egit_tiklandi = st.button(
                "Modeli Eğit ve Değerlendir", use_container_width=True
            )

    if egit_tiklandi:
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

        st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Accuracy", f"{sonuc['accuracy']:.4f}")
        m2.metric("Precision", f"{sonuc['precision']:.4f}")
        m3.metric("Recall", f"{sonuc['recall']:.4f}")
        m4.metric("F1 (Macro)", f"{sonuc['f1']:.4f}")
        m5.metric("CV Ort (3-kat)", f"{sonuc['cv_ort']:.4f}")

        st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.image(kayitli["matris_yolu"], use_column_width=True)

        siniflandirici = kayitli.get("siniflandirici")
        if siniflandirici is not None:
            st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
            with st.container(border=True):
                st.subheader("Canlı Tahmin Dene")
                st.caption(
                    "Öne çıkan biyolojik özellikleri girerek seçili modelle "
                    "canlı takım tahmini yapabilirsiniz (diğer özellikler ve "
                    "coğrafi koordinatlar veri seti medyanıyla otomatik doldurulur)."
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

                st.markdown("**Hazır Senaryo Yükle**")
                senaryo_sutunlari = st.columns(len(_HAZIR_SENARYOLAR))
                for sutun_btn, (senaryo_adi, degerler) in zip(
                    senaryo_sutunlari, _HAZIR_SENARYOLAR.items()
                ):
                    if sutun_btn.button(
                        senaryo_adi, key=f"senaryo_{senaryo_adi}", use_container_width=True
                    ):
                        for sutun_adi, deger in degerler.items():
                            if sutun_adi in girdi_ozellikleri:
                                st.session_state[f"canli_tahmin_{sutun_adi}"] = (
                                    int(deger)
                                    if sutun_adi == "1-1_ActivityCycle"
                                    else float(deger)
                                )

                kullanici_girdileri: dict[str, float] = {}
                for i in range(0, len(girdi_ozellikleri), 3):
                    satir = girdi_ozellikleri[i : i + 3]
                    sutunlar = st.columns(len(satir))
                    for sutun_widget, sutun_adi in zip(sutunlar, satir):
                        etiket = _PANTHERIA_ETIKETLER.get(sutun_adi, sutun_adi)
                        widget_key = f"canli_tahmin_{sutun_adi}"
                        if sutun_adi == "1-1_ActivityCycle":
                            if widget_key not in st.session_state:
                                varsayilan_aktivite = int(
                                    round(float(medyanlar.get(sutun_adi, 1)))
                                )
                                st.session_state[widget_key] = (
                                    varsayilan_aktivite
                                    if varsayilan_aktivite in (1, 2, 3)
                                    else 1
                                )
                            kullanici_girdileri[sutun_adi] = float(
                                sutun_widget.selectbox(
                                    etiket,
                                    options=[1, 2, 3],
                                    format_func=lambda v: _AKTIVITE_DONGUSU_ETIKETLER[v],
                                    key=widget_key,
                                )
                            )
                        else:
                            if widget_key not in st.session_state:
                                st.session_state[widget_key] = float(
                                    medyanlar.get(sutun_adi, 0.0)
                                )
                            kullanici_girdileri[sutun_adi] = sutun_widget.number_input(
                                etiket,
                                key=widget_key,
                            )

                if st.button("Tahmin Et", key="canli_tahmin_btn"):
                    girdi = _canli_tahmin_girdisi_hazirla(
                        df, siniflandirici.ozellikler, kullanici_girdileri
                    )
                    tahmin_sonuc = siniflandirici.detayli_tahmin_et(girdi, ilk_n=3)
                    tahmin_etiketi = html.escape(takim_etiketi(tahmin_sonuc["tahmin"]))
                    olasilik = tahmin_sonuc["olasilik"]
                    olasilik_rozet = (
                        f'<span class="sonuc-olasilik">Güven: %{olasilik * 100:.1f}</span>'
                        if olasilik is not None
                        else ""
                    )
                    st.markdown(
                        f'<div class="sonuc-karti">'
                        f'<div class="sonuc-etiket">Tahmin Edilen Takım</div>'
                        f'<p class="sonuc-deger">{tahmin_etiketi}</p>'
                        f"{olasilik_rozet}"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

                    if tahmin_sonuc["en_olasi_siniflar"]:
                        st.markdown("**En Olası İlk 3 Takım**")
                        for sinif_adi, oran in tahmin_sonuc["en_olasi_siniflar"]:
                            st.write(
                                f"{takim_etiketi(sinif_adi)} — **%{oran * 100:.1f}**"
                            )
                            st.progress(min(max(float(oran), 0.0), 1.0))


_ORNEK_ASISTAN_SORULARI: list[str] = [
    "Acinonyx jubatus (Çita) hakkında veri setindeki bilgiler neler?",
    "Panthera leo ile Tursiops truncatus türlerini karşılaştır.",
    "Veri setinde en çok tür hangi takımda bulunuyor?",
]


def _asistan_avatar_yolu() -> str | None:
    """Varsa İSTE arma dosyasının yolunu döndürür, yoksa None."""
    for aday in (
        PROJE_KOK / "data" / "iste_arma.png",
        PROJE_KOK / "assets" / "iste_arma.png",
    ):
        if aday.exists():
            return str(aday)
    return None


def _kullanici_balonu_goster(metin: str) -> None:
    """Kullanıcı mesajını sağa yaslı, yazı boyu kadar genişlikte balon olarak çizer."""
    guvenli = html.escape(metin).replace("\n", "<br>")
    st.markdown(
        '<div class="kullanici-satir">'
        f'<div class="kullanici-balon">{guvenli}</div>'
        '<div class="kullanici-ikon">'
        '<svg viewBox="0 0 24 24" width="16" height="16" fill="#FFFFFF">'
        '<circle cx="12" cy="8" r="4"/>'
        '<path d="M4 20c0-4 3.6-6.5 8-6.5s8 2.5 8 6.5z"/>'
        "</svg></div></div>",
        unsafe_allow_html=True,
    )


def _ai_asistan_sekmesi(df: pd.DataFrame) -> None:
    """PanTHERIA veri seti üzerinde mini-RAG destekli AI asistan sohbet sekmesi."""
    if "asistan_gecmisi" not in st.session_state:
        st.session_state["asistan_gecmisi"] = []

    api_key = api_anahtari_al()
    asistan_avatar = _asistan_avatar_yolu()

    with st.container(border=True):
        ust_sol, ust_sag = st.columns([4, 1])
        with ust_sol:
            st.caption(
                "PanTHERIA veri setindeki memeli türleri ve takımları hakkında "
                "doğal dilde soru sorabilirsiniz. Yanıtlar yalnızca veri setinden "
                "çekilen bağlam kullanılarak üretilir."
            )
        with ust_sag:
            if st.button(
                "Sohbeti Temizle", key="asistan_temizle", use_container_width=True
            ):
                st.session_state["asistan_gecmisi"] = []
                st.rerun()

        st.markdown("**Örnek Sorular**")
        ornek_sutunlar = st.columns(len(_ORNEK_ASISTAN_SORULARI))
        secilen_ornek: str | None = None
        for idx, (sutun, ornek_soru) in enumerate(
            zip(ornek_sutunlar, _ORNEK_ASISTAN_SORULARI)
        ):
            if sutun.button(
                ornek_soru, key=f"asistan_ornek_{idx}", use_container_width=True
            ):
                secilen_ornek = ornek_soru

    if not api_key:
        st.info(
            "**Gemini API anahtarı bulunamadı.** Asistanı kullanmak için proje "
            "klasöründe `.streamlit/secrets.toml` dosyasını oluşturup aşağıdaki "
            "satırı ekleyin (veya `GEMINI_API_KEY` ortam değişkenini tanımlayın):\n\n"
            '```toml\nGEMINI_API_KEY = "BURAYA_API_ANAHTARINIZI_YAZIN"\n```'
        )
        return

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    sohbet_kutusu = st.container(height=520, border=True)

    yazilan_soru = st.chat_input(
        "Örn. Aslan ile çitayı karşılaştır veya Rodentia takımı hakkında bilgi ver..."
    )
    aktif_soru = secilen_ornek or yazilan_soru

    with sohbet_kutusu:
        if not st.session_state["asistan_gecmisi"] and not aktif_soru:
            with st.chat_message("assistant", avatar=asistan_avatar):
                st.markdown(
                    "Merhaba! Yukarıdaki örnek sorulardan birini seçebilir "
                    "veya aşağıdaki kutudan kendi sorunuzu yazabilirsiniz."
                )

        for mesaj in st.session_state["asistan_gecmisi"]:
            if mesaj["role"] == "user":
                _kullanici_balonu_goster(mesaj["content"])
            else:
                with st.chat_message("assistant", avatar=asistan_avatar):
                    st.markdown(mesaj["content"])
                    if mesaj.get("baglam"):
                        with st.expander("Kullanılan PanTHERIA Verisi", expanded=False):
                            st.markdown(mesaj["baglam"])

        if aktif_soru:
            st.session_state["asistan_gecmisi"].append(
                {"role": "user", "content": aktif_soru}
            )
            _kullanici_balonu_goster(aktif_soru)

            baglam, _, _ = baglam_olustur(aktif_soru, df, _PANTHERIA_ETIKETLER)
            with st.chat_message("assistant", avatar=asistan_avatar):
                with st.spinner("PanTHERIA verileri taranıyor ve yanıt hazırlanıyor..."):
                    yanit, hata = yanit_uret(aktif_soru, baglam, api_key)

                if hata:
                    gosterilen = hata
                    st.error(hata)
                else:
                    gosterilen = yanit or ""
                    st.markdown(gosterilen)

                with st.expander("Kullanılan PanTHERIA Verisi", expanded=False):
                    st.markdown(baglam)

            st.session_state["asistan_gecmisi"].append(
                {"role": "assistant", "content": gosterilen, "baglam": baglam}
            )


def main() -> None:
    """Streamlit uygulamasının ana giriş noktası."""
    st.markdown(_OZEL_CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="hero-banner">
            <span class="hero-ust-etiket">Biyoinformatik &amp; Makine Öğrenmesi</span>
            <h1 class="hero-baslik">Taksonomi ve Veri Analizi</h1>
            <p class="hero-alt">Ağaç veri yapısı, ekolojik kümeleme ve sınıflandırma modelleri ile etkileşimli analiz arayüzü</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Bu uygulama nedir, nasıl kullanılır?", expanded=False):
        st.markdown(
            """
            - **Ortak Ata:** İki memeli türünü seçerek en yakın ortak atalarını ve aralarındaki taksonomik adım mesafesini hesaplar.
            - **Tür Kataloğu:** Takım filtresi kullanarak türlerin PanTHERIA veri setindeki biyolojik ve ekolojik kayıtlarını listeler.
            - **Dendrogram:** Seçilen takımdaki türlerin sayısal özelliklerine göre hiyerarşik benzerlik ağacı çizer.
            - **Modeller:** Random Forest ve KNN algoritmalarını eğiterek doğruluk metriklerini ve karmaşıklık matrisini sunar.
            - **AI Asistan:** PanTHERIA veri seti üzerinde mini-RAG destekli doğal dil soruları yanıtlar.
            """
        )

    df, agac = _verileri_yukle()

    with st.sidebar:
        st.subheader("Proje Hakkında")
        st.markdown(
            """
            <div class="sidebar-bilgi-karti">
                <p><strong>Veri Kaynağı:</strong> PanTHERIA memeli veri seti (görsel ve ses için Wikipedia &amp; Wikimedia Commons)</p>
                <p><strong>Kullanılan Yöntemler:</strong> Random Forest, KNN, Ward Hiyerarşik Kümeleme (Dendrogram)</p>
                <p><strong>Ortak Ata Mantığı:</strong> Ağaç üzerinde özyinelemeli yol çıkarma ile en yakın ortak ata ve taksonomik adım mesafesi hesabı</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    sekme1, sekme2, sekme3, sekme4, sekme5 = st.tabs(
        [
            "Ortak Ata",
            "Tür Kataloğu",
            "Dendrogram",
            "Modeller",
            "AI Asistan",
        ]
    )

    with sekme1:
        _ortak_ata_sekmesi(df, agac)
    with sekme2:
        _tur_katalogu_sekmesi(df)
    with sekme3:
        _dendrogram_sekmesi(df)
    with sekme4:
        _model_laboratuvari_sekmesi(df)
    with sekme5:
        _ai_asistan_sekmesi(df)


if __name__ == "__main__":
    main()
