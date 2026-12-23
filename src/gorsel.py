"""Veri görselleştirme: dendrogram ve karmaşıklık matrisi çizim modülü."""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.veri import ozellik_sutunlari, pantheria_ozellik_sutunlari


def dendrogram_ciz(
    df: pd.DataFrame, dosya_yolu: str | Path = "dendrogram.png"
) -> str:
    """Türlerin biyolojik özelliklerine göre yatay Ward dendrogramı çizer ve kaydeder.

    Args:
        df: Tür adlarını ('tur_adi') ve özellik sütunlarını içeren DataFrame.
        dosya_yolu: Oluşturulan PNG dosyasının kaydedileceği yol.

    Returns:
        Kaydedilen görsel dosyasının yolu (str).
    """
    yol = Path(dosya_yolu)
    if yol.parent != Path("."):
        yol.parent.mkdir(parents=True, exist_ok=True)

    ozellikler = ozellik_sutunlari(df)
    X_olcekli = StandardScaler().fit_transform(df[ozellikler])
    baglanti_matrisi = linkage(X_olcekli, method="ward")

    fig, ax = plt.subplots(figsize=(10, 14))
    dendrogram(
        baglanti_matrisi,
        labels=df["tur_adi"].tolist(),
        orientation="right",
        leaf_font_size=9,
        ax=ax,
    )
    ax.set_title(
        "Türlerin Biyolojik Özelliklerine Göre Hiyerarşik Kümeleme Dendrogramı",
        fontsize=13,
        pad=14,
    )
    ax.set_xlabel("Ward Uzaklığı (Benzerlik Mesafesi)", fontsize=11)
    ax.set_ylabel("Türler", fontsize=11)
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    fig.savefig(yol, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(yol)


def karmasiklik_matrisi_ciz(
    sonuc_sozlugu: dict[str, Any],
    model_adi: str = "Random Forest",
    dosya_yolu: str | Path = "karmasiklik_matrisi.png",
) -> str:
    """Model değerlendirme sonucundan karmaşıklık matrisi (heatmap) çizer ve kaydeder.

    Args:
        sonuc_sozlugu: TurSiniflandirici.egit_ve_degerlendir() çıktı sözlüğü.
        model_adi: Grafik başlığında gösterilecek model adı.
        dosya_yolu: Oluşturulan PNG dosyasının kaydedileceği yol.

    Returns:
        Kaydedilen görsel dosyasının yolu (str).
    """
    yol = Path(dosya_yolu)
    if yol.parent != Path("."):
        yol.parent.mkdir(parents=True, exist_ok=True)

    matris = sonuc_sozlugu["karma_matris"]
    siniflar = sonuc_sozlugu["siniflar"]
    dogruluk = sonuc_sozlugu.get("accuracy", 0.0)

    boyut = max(8.0, len(siniflar) * 0.75)
    fig, ax = plt.subplots(figsize=(boyut + 1.5, boyut))
    sns.heatmap(
        matris,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=siniflar,
        yticklabels=siniflar,
        ax=ax,
    )
    ax.set_title(
        f"{model_adi} - Karmaşıklık Matrisi (Doğruluk: {dogruluk:.2%})",
        fontsize=12,
        pad=12,
    )
    ax.set_xlabel("Tahmin Edilen Sınıf", fontsize=11)
    ax.set_ylabel("Gerçek Sınıf", fontsize=11)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    fig.savefig(yol, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(yol)


def pantheria_dendrogram_ciz(
    df: pd.DataFrame,
    takim: str | None = None,
    maks_tur: int = 40,
    dosya_yolu: str | Path = "pantheria_dendrogram.png",
    fig_dondur: bool = False,
) -> str | tuple[str, plt.Figure]:
    """PanTHERIA türleri için ekolojik özelliklere dayalı yatay dendrogram çizer.

    Args:
        df: Temizlenmiş PanTHERIA DataFrame nesnesi.
        takim: Filtrelenecek memeli takımı (MSW05_Order). None ise en dolu türler seçilir.
        maks_tur: Dendrogramda gösterilecek en fazla tür sayısı.
        dosya_yolu: Oluşturulan PNG dosyasının kaydedileceği yol.
        fig_dondur: True ise (dosya_yolu, matplotlib Figure) demeti döndürür.

    Returns:
        Kaydedilen görselin yolu (veya fig_dondur=True ise (yol, fig) demeti).
    """
    yol = Path(dosya_yolu)
    if yol.parent != Path("."):
        yol.parent.mkdir(parents=True, exist_ok=True)

    alt_df = df.copy()
    if takim:
        alt_df = alt_df[
            alt_df["MSW05_Order"].astype(str).str.strip().str.casefold()
            == takim.strip().casefold()
        ].copy()

    ozellikler = pantheria_ozellik_sutunlari(df)
    alt_df = alt_df.assign(
        _doluluk=alt_df[ozellikler].notna().sum(axis=1)
    ).sort_values("_doluluk", ascending=False)
    alt_df = alt_df.head(maks_tur).drop(columns=["_doluluk"])

    gecerli_ozellikler = [
        sutun for sutun in ozellikler if alt_df[sutun].notna().any()
    ]
    X_dolu = SimpleImputer(strategy="median").fit_transform(
        alt_df[gecerli_ozellikler]
    )
    X_olcekli = StandardScaler().fit_transform(X_dolu)
    baglanti_matrisi = linkage(X_olcekli, method="ward")

    yukseklik = max(8.0, len(alt_df) * 0.32)
    fig, ax = plt.subplots(figsize=(10, yukseklik))
    dendrogram(
        baglanti_matrisi,
        labels=alt_df["MSW05_Binomial"].astype(str).tolist(),
        orientation="right",
        leaf_font_size=9,
        ax=ax,
    )
    baslik_ek = f" ({takim} Takımı)" if takim else " (Genel Örneklem)"
    ax.set_title(
        f"PanTHERIA Ekolojik Özellik Dendrogramı{baslik_ek} - {len(alt_df)} Tür",
        fontsize=12,
        pad=12,
    )
    ax.set_xlabel("Ward Uzaklığı (Benzerlik Mesafesi)", fontsize=11)
    ax.set_ylabel("Türler (MSW05_Binomial)", fontsize=11)
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    fig.savefig(yol, dpi=150, bbox_inches="tight")
    if fig_dondur:
        return str(yol), fig

    plt.close(fig)
    return str(yol)
