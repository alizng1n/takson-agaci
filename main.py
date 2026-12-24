"""Taksonomik Ağaç ve Canlılar Kataloğu terminal uygulaması."""

from typing import Any

import pandas as pd

from src.agac import agaci_yazdir, ortak_ata_ve_mesafe
from src.gorsel import dendrogram_ciz, karmasiklik_matrisi_ciz
from src.model import MODELS_DIZINI, TurSiniflandirici, goreli_yol_metni
from src.utils import baslik_yazdir, evet_hayir_al, tam_sayi_al
from src.veri import (
    PANTHERIA_AGAC_YOLU,
    agac_yukle,
    csv_yukle,
    pantheria_agac_olustur,
    pantheria_tur_bilgisi,
    pantheria_yukle,
    takim_etiketi,
    tur_bilgisi_getir,
)

TUR_RF_MODEL_YOLU = MODELS_DIZINI / "tur_rf.joblib"

_IKILI_SORULAR: list[tuple[str, str]] = [
    ("tuy_var", "Tüyü (kuş tüyü) var mı? (e/h): "),
    ("yumurtlar", "Yumurtlayarak mı ürer? (e/h): "),
    ("sut_uretimi", "Süt üretir mi? (e/h): "),
    ("suda_yasar", "Suda veya yarı sucul ortamda yaşar mı? (e/h): "),
    ("ucar", "Uçabilir mi? (e/h): "),
    ("etobur", "Etobur mu? (e/h): "),
    ("dis_var", "Dişi var mı? (e/h): "),
    ("omurgali", "Omurgalı mı? (e/h): "),
    ("solunum_akciger", "Akciğer solunumu yapar mı? (e/h): "),
    ("zehirli", "Zehirli mi? (e/h): "),
    ("yuzgec", "Yüzgeci var mı? (e/h): "),
    ("kuyruk", "Kuyruğu var mı? (e/h): "),
]


def _menu_goster() -> None:
    """Ana menü seçeneklerini ekrana yazdırır."""
    baslik_yazdir("TAKSONOMİK AĞAÇ VE CANLILAR KATALOĞU")
    print("[1] Taksonomik Ağacı Görüntüle (ASCII Ağaç)")
    print("[2] İki Tür Arasındaki Ortak Ata ve Evrimsel Mesafeyi Bul")
    print("[3] Bir Türün Özelliklerini İncele (Katalog Araması)")
    print("[4] ML Modellerini Eğit ve Karşılaştır (Random Forest vs KNN)")
    print("[5] Dendrogram (Benzerlik Ağacı) ve Karmaşıklık Matrisi Üret")
    print("[6] Yeni Bir Canlının Sınıfını Tahmin Et (13 özellik sorarak)")
    print("[7] Modeli Yeniden Eğit ve Kaydet (Random Forest)")
    print("[0] Çıkış")


def _pantheria_agaci_getir() -> dict[str, Any]:
    """PanTHERIA taksonomik ağacını diskten yükler; yoksa oluşturup kaydeder."""
    if PANTHERIA_AGAC_YOLU.exists():
        return agac_yukle(PANTHERIA_AGAC_YOLU)
    return pantheria_agac_olustur(pantheria_yukle(), PANTHERIA_AGAC_YOLU)


def _ortak_ata_isle(agac: dict[str, Any]) -> None:
    """Kullanıcıdan iki tür alıp ortak ata ve evrimsel mesafeyi gösterir."""
    tur1 = input("1. Tür adı (örn. Panthera leo): ").strip()
    tur2 = input("2. Tür adı (örn. Tursiops truncatus): ").strip()
    sonuc = ortak_ata_ve_mesafe(agac, tur1, tur2)

    if sonuc is None:
        print("Belirtilen türlerden biri veya her ikisi ağaçta bulunamadı.")
        return

    yol1 = [takim_etiketi(ad) for ad in sonuc["yol1"]]
    yol2 = [takim_etiketi(ad) for ad in sonuc["yol2"]]
    ortak_ata = takim_etiketi(sonuc["ortak_ata"])

    print(f"\n1. Tür      : {sonuc['tur1']}")
    print(f"   Yol      : {' -> '.join(yol1)}")
    print(f"2. Tür      : {sonuc['tur2']}")
    print(f"   Yol      : {' -> '.join(yol2)}")
    print(f"Ortak Ata   : {ortak_ata}")
    print(f"Adım Mesafe : {sonuc['mesafe']}")


def _tur_incele_isle(
    df: pd.DataFrame, pantheria_df: pd.DataFrame | None = None
) -> None:
    """Kullanıcıdan Türkçe veya bilimsel ad alıp katalog/PanTHERIA bilgilerini yazdırır."""
    tur_adi = input(
        "Aranacak tür veya bilimsel ad (örn. Aslan / Panthera leo): "
    ).strip()
    bilgi = tur_bilgisi_getir(df, tur_adi)

    if bilgi is not None:
        print(f"\n--- {bilgi['tur_adi']} ({bilgi['bilimsel_ad']}) ---")
        for anahtar, deger in bilgi.items():
            if anahtar not in {"tur_adi", "bilimsel_ad"}:
                print(f"  {anahtar:<18}: {deger}")
        return

    if pantheria_df is None:
        pantheria_df = pantheria_yukle()

    p_bilgi = pantheria_tur_bilgisi(pantheria_df, tur_adi)
    if p_bilgi is None:
        print(
            f"'{tur_adi}' adlı tür katalogda ve PanTHERIA veri setinde bulunamadı."
        )
        return

    print(f"\n--- {p_bilgi.get('MSW05_Binomial', tur_adi)} (PanTHERIA) ---")
    takim_degeri = p_bilgi.get("MSW05_Order")
    print(
        f"  {'Takım':<28}: "
        f"{takim_etiketi(str(takim_degeri)) if takim_degeri is not None else '-'}"
    )
    print(f"  {'Aile':<28}: {p_bilgi.get('MSW05_Family', '-')}")
    print(f"  {'Cins':<28}: {p_bilgi.get('MSW05_Genus', '-')}")
    for anahtar, deger in p_bilgi.items():
        if not str(anahtar).startswith("MSW05_"):
            print(f"  {anahtar:<28}: {deger}")


def _modelleri_karsilastir_isle(df: pd.DataFrame) -> dict[str, Any]:
    """Random Forest ve KNN modellerini eğitip metriklerini karşılaştırır."""
    rf_sonuc = TurSiniflandirici("rf").egit_ve_degerlendir(df)
    knn_sonuc = TurSiniflandirici("knn").egit_ve_degerlendir(df)

    baslik = f"{'Metrik':<14} | {'Random Forest':>14} | {'KNN':>14}"
    print(f"\n{baslik}")
    print("-" * len(baslik))
    metrikler = [
        ("Accuracy", "accuracy"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("F1 (Macro)", "f1"),
        ("CV Ort (3-kat)", "cv_ort"),
    ]
    for etiket, anahtar in metrikler:
        print(
            f"{etiket:<14} | {rf_sonuc[anahtar]:>14.4f} | {knn_sonuc[anahtar]:>14.4f}"
        )
    return rf_sonuc


def _rf_model_getir_veya_egit(
    df: pd.DataFrame, yeniden_egit: bool = False
) -> TurSiniflandirici:
    """Kayıtlı Random Forest modelini yükler; yoksa veya istenirse eğitip kaydeder."""
    if not yeniden_egit and TUR_RF_MODEL_YOLU.exists():
        model = TurSiniflandirici.yukle(TUR_RF_MODEL_YOLU)
        print(f"Kayıtlı model diskten yüklendi: {goreli_yol_metni(TUR_RF_MODEL_YOLU)}")
        return model

    model = TurSiniflandirici("rf")
    model.egit_ve_degerlendir(df)
    kaydedilen = model.kaydet(TUR_RF_MODEL_YOLU)
    print(f"Model eğitildi ve diske kaydedildi: {goreli_yol_metni(kaydedilen)}")
    return model


def _gorsel_uret_isle(df: pd.DataFrame) -> None:
    """Dendrogram ve Random Forest karmaşıklık matrisini PNG olarak üretir."""
    model = _rf_model_getir_veya_egit(df)
    rf_sonuc = model.son_sonuc or model.egit_ve_degerlendir(df)
    dend_yol = dendrogram_ciz(df, "dendrogram.png")
    matris_yol = karmasiklik_matrisi_ciz(
        rf_sonuc, model_adi="Random Forest", dosya_yolu="karmasiklik_matrisi.png"
    )
    print(f"Dendrogram kaydedildi        : {dend_yol}")
    print(f"Karmaşıklık matrisi kaydedildi: {matris_yol}")


def _yeni_canli_tahmin_isle(df: pd.DataFrame) -> None:
    """Kullanıcıdan 13 özellik alıp kayıtlı Random Forest ile sınıf tahmini yapar."""
    print("\nCanlının biyolojik özelliklerini giriniz:")
    ozellikler: dict[str, int] = {}
    for sutun, soru in _IKILI_SORULAR:
        ozellikler[sutun] = evet_hayir_al(soru)
    ozellikler["bacak_sayisi"] = tam_sayi_al(
        "Bacak sayısı (0, 2, 4, 6, 8): ", alt=0, ust=8
    )

    model = _rf_model_getir_veya_egit(df)
    sonuc = model.detayli_tahmin_et(ozellikler, ilk_n=3)

    print(f"\nTahmin Edilen Sınıf: {sonuc['tahmin']}")
    if sonuc["olasilik"] is not None:
        print(f"Tahmin Olasılığı   : {sonuc['olasilik']:.2%}")
        if sonuc["olasilik"] < 0.60:
            print(
                "Düşük güven: Girdiğiniz özellikler çelişkili veya "
                "veri setinde nadir bir kombinasyon olabilir."
            )

    if sonuc["en_olasi_siniflar"]:
        print("\nEn Olası İlk 3 Sınıf:")
        for sinif_adi, olasilik in sonuc["en_olasi_siniflar"]:
            dolu = round(olasilik * 20)
            cubuk = "█" * dolu + "░" * (20 - dolu)
            print(f"  {sinif_adi:<16} {olasilik:>6.2%}  {cubuk}")

    if sonuc["onemli_ozellikler"]:
        print("\nKararda En Etkili İlk 3 Özellik:")
        for ozellik_adi, onem in sonuc["onemli_ozellikler"]:
            deger = ozellikler.get(ozellik_adi, "-")
            print(f"  {ozellik_adi:<18} (önem: {onem:.2%}, girilen: {deger})")


def _modeli_yeniden_egit_isle(df: pd.DataFrame) -> None:
    """Random Forest modelini sıfırdan eğitir ve diske kaydeder."""
    model = _rf_model_getir_veya_egit(df, yeniden_egit=True)
    if model.son_sonuc is not None:
        print(f"Test Doğruluğu (Accuracy): {model.son_sonuc['accuracy']:.4f}")


def main() -> None:
    """Uygulamayı başlatır ve etkileşimli terminal menüsünü çalıştırır."""
    try:
        agac = agac_yukle()
        pantheria_agac = _pantheria_agaci_getir()
        df = csv_yukle()
    except Exception as hata:
        print(f"Veri yükleme hatası: {hata}")
        return

    while True:
        _menu_goster()
        secim = tam_sayi_al("\nSeçiminiz (0-7): ", alt=0, ust=7)

        if secim == 0:
            print("Programdan çıkılıyor. Hoşça kalın!")
            break
        elif secim == 1:
            baslik_yazdir("TAKSONOMİK AĞAÇ")
            agaci_yazdir(agac)
        elif secim == 2:
            baslik_yazdir("ORTAK ATA VE EVRİMSEL MESAFE (PanTHERIA)")
            _ortak_ata_isle(pantheria_agac)
        elif secim == 3:
            baslik_yazdir("TÜR KATALOĞU ARAMASI")
            _tur_incele_isle(df)
        elif secim == 4:
            baslik_yazdir("MODEL KARŞILAŞTIRMASI (RF vs KNN)")
            _modelleri_karsilastir_isle(df)
        elif secim == 5:
            baslik_yazdir("GÖRSEL ÇIKTI ÜRETİMİ")
            _gorsel_uret_isle(df)
        elif secim == 6:
            baslik_yazdir("YENİ CANLI SINIF TAHMİNİ")
            _yeni_canli_tahmin_isle(df)
        elif secim == 7:
            baslik_yazdir("MODELİ YENİDEN EĞİT VE KAYDET")
            _modeli_yeniden_egit_isle(df)


if __name__ == "__main__":
    main()
