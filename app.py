"""Memeli Taksonomi ve Veri Analizi Streamlit web arayüzü."""

import html
from typing import Any

import pandas as pd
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
)

st.set_page_config(
    page_title="Memeli Taksonomi ve Veri Analizi",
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
    background-color: #F8FAFC;
    border: 1px solid #D9E2EC;
    border-radius: 8px;
    padding: 0.85rem 1rem;
    color: #1F2933;
    font-size: 0.95rem;
    line-height: 1.55;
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
        st.metric("En Yakın Ortak Ata", sonuc["ortak_ata"])
    with m2:
        st.metric("Taksonomik Adım Mesafesi", sonuc["mesafe"])

    yol1_metin = html.escape(" -> ".join(sonuc["yol1"]))
    yol2_metin = html.escape(" -> ".join(sonuc["yol2"]))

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


def _tur_katalogu_sekmesi(df: pd.DataFrame) -> None:
    """Takım filtresiyle türlerin biyolojik ve ekolojik özelliklerini listeler."""
    st.caption(
        "Takım filtresiyle bir memeli türü seçip PanTHERIA veri setindeki "
        "dolu biyolojik ve ekolojik özelliklerini inceleyebilirsiniz."
    )
    takimlar = sorted(df["MSW05_Order"].astype(str).unique().tolist())

    kol1, kol2 = st.columns(2)
    with kol1:
        secilen_takim = st.selectbox("Takım Filtresi (MSW05_Order)", takimlar)
    takim_turleri = sorted(
        df[df["MSW05_Order"] == secilen_takim]["MSW05_Binomial"]
        .astype(str)
        .unique()
        .tolist()
    )
    with kol2:
        secilen_tur = st.selectbox("Tür Seçiniz (MSW05_Binomial)", takim_turleri)

    bilgi = pantheria_tur_bilgisi(df, secilen_tur)
    if bilgi is None:
        st.warning("Tür bilgisi bulunamadı.")
        return

    tablo_df = pd.DataFrame(
        [{"Özellik": anahtar, "Değer": str(deger)} for anahtar, deger in bilgi.items()]
    )
    st.dataframe(tablo_df, use_container_width=True, hide_index=True)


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
            "Takım Seçiniz", secenekler, index=varsayilan_indeks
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
            _, sonuc, model_yolu = _pantheria_modeli_egit_ve_kaydet(
                df, model_tipi, min_ornek
            )
            model_adi = "Random Forest" if model_tipi == "rf" else "KNN"
            matris_yolu = karmasiklik_matrisi_ciz(
                sonuc,
                model_adi=f"PanTHERIA {model_adi}",
                dosya_yolu="pantheria_karmasiklik_matrisi.png",
            )
            st.session_state["model_lab_sonuc"] = {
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


def main() -> None:
    """Streamlit uygulamasının ana giriş noktası."""
    st.markdown(_OZEL_CSS, unsafe_allow_html=True)

    st.title("Memeli Taksonomi ve Veri Analizi")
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
        st.header("Veri Seti Özeti")
        s1, s2 = st.columns(2)
        s1.metric("Toplam Tür", f"{df['MSW05_Binomial'].nunique():,}".replace(",", "."))
        s2.metric("Takım", df["MSW05_Order"].nunique())
        s3, s4 = st.columns(2)
        s3.metric("Aile", df["MSW05_Family"].nunique())
        s4.metric("Cins", f"{df['MSW05_Genus'].nunique():,}".replace(",", "."))
        st.divider()
        st.subheader("Kullanım Notu")
        st.write(
            "Sekmeler üzerinden taksonomik ağaç sorguları yapabilir, tür "
            "özelliklerini inceleyebilir, dendrogram üretebilir ve "
            "sınıflandırma modellerini test edebilirsiniz."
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
