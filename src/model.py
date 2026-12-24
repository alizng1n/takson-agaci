"""Tür sınıflandırma için makine öğrenmesi modeli eğitim, kaydetme ve tahmin modülü."""

from pathlib import Path
from typing import Any, TypeVar

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.veri import ozellik_sutunlari, pantheria_ozellik_sutunlari

PROJE_KOK = Path(__file__).resolve().parent.parent
MODELS_DIZINI = PROJE_KOK / "models"


def goreli_yol_metni(yol: str | Path) -> str:
    """Verilen yolu mümkünse proje köküne göreli POSIX metnine çevirir."""
    hedef = Path(yol).resolve()
    try:
        return hedef.relative_to(PROJE_KOK).as_posix()
    except ValueError:
        return Path(yol).as_posix()

_TSiniflandirici = TypeVar("_TSiniflandirici", bound="_TabanSiniflandirici")


class _TabanSiniflandirici:
    """Sınıflandırma modelleri için ortak tahmin, kaydetme ve yükleme davranışları."""

    model: Any
    model_tipi: str
    ozellikler: list[str]
    siniflar: list[str]
    egitildi: bool
    son_sonuc: dict[str, Any] | None

    def _temel_alanlari_baslat(self, model_tipi: str) -> None:
        self.model_tipi = model_tipi
        self.ozellikler = []
        self.siniflar = []
        self.egitildi = False
        self.son_sonuc = None

    def tahmin_et(
        self, ozellik_sozlugu: dict[str, int | float]
    ) -> tuple[str, float | None]:
        """Verilen özellik sözlüğü için sınıf tahmini ve olasılık döndürür.

        Args:
            ozellik_sozlugu: Modelin beklediği özellik adları ve sayısal değerleri.

        Returns:
            (tahmin_edilen_sinif, en_yuksek_olasilik) demeti.

        Raises:
            RuntimeError: Model henüz eğitilmeden tahmin yapılmak istenirse.
        """
        if not self.egitildi:
            raise RuntimeError(
                "Model henüz eğitilmedi. Önce egit_ve_degerlendir() çağrılmalıdır."
            )

        girdi_df = pd.DataFrame([ozellik_sozlugu])[self.ozellikler]
        tahmin = str(self.model.predict(girdi_df)[0])

        olasilik: float | None = None
        if hasattr(self.model, "predict_proba"):
            olasilik = float(self.model.predict_proba(girdi_df).max())

        return tahmin, olasilik

    def detayli_tahmin_et(
        self, ozellik_sozlugu: dict[str, int | float], ilk_n: int = 3
    ) -> dict[str, Any]:
        """Sınıf tahmini, en olası ilk N sınıf ve etkili özellikleri döndürür.

        Args:
            ozellik_sozlugu: Modelin beklediği özellik adları ve sayısal değerleri.
            ilk_n: Döndürülecek en olası sınıf ve en etkili özellik sayısı.

        Returns:
            tahmin, olasilik, en_olasi_siniflar ve onemli_ozellikler anahtarlarını
            içeren sözlük.

        Raises:
            RuntimeError: Model henüz eğitilmeden tahmin yapılmak istenirse.
        """
        if not self.egitildi:
            raise RuntimeError(
                "Model henüz eğitilmedi. Önce egit_ve_degerlendir() çağrılmalıdır."
            )

        girdi_df = pd.DataFrame([ozellik_sozlugu])[self.ozellikler]
        tahmin = str(self.model.predict(girdi_df)[0])

        olasilik: float | None = None
        en_olasi_siniflar: list[tuple[str, float]] = []
        if hasattr(self.model, "predict_proba"):
            olasiliklar = self.model.predict_proba(girdi_df)[0]
            olasilik = float(olasiliklar.max())
            sinif_etiketleri = getattr(self.model, "classes_", self.siniflar)
            sirali = sorted(
                zip(sinif_etiketleri, olasiliklar),
                key=lambda x: float(x[1]),
                reverse=True,
            )
            en_olasi_siniflar = [
                (str(s), float(p)) for s, p in sirali[:ilk_n]
            ]

        onemli_ozellikler: list[tuple[str, float]] = []
        if hasattr(self.model, "feature_importances_"):
            sirali_onem = sorted(
                zip(self.ozellikler, self.model.feature_importances_),
                key=lambda x: float(x[1]),
                reverse=True,
            )
            onemli_ozellikler = [
                (str(ad), float(skor)) for ad, skor in sirali_onem[:ilk_n]
            ]

        return {
            "tahmin": tahmin,
            "olasilik": olasilik,
            "en_olasi_siniflar": en_olasi_siniflar,
            "onemli_ozellikler": onemli_ozellikler,
        }

    def kaydet(self, yol: str | Path) -> Path:
        """Eğitilmiş modeli ve meta verilerini joblib ile diske kaydeder.

        Args:
            yol: Modelin kaydedileceği dosya yolu.

        Returns:
            Kaydedilen dosyanın Path nesnesi.

        Raises:
            RuntimeError: Model henüz eğitilmeden kaydedilmek istenirse.
        """
        if not self.egitildi:
            raise RuntimeError(
                "Model henüz eğitilmedi. Kaydetmeden önce egit_ve_degerlendir() çağrılmalıdır."
            )

        hedef = Path(yol)
        hedef.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": self.model,
                "model_tipi": self.model_tipi,
                "ozellikler": self.ozellikler,
                "siniflar": self.siniflar,
                "egitildi": self.egitildi,
                "son_sonuc": self.son_sonuc,
            },
            hedef,
        )
        return hedef

    @classmethod
    def yukle(cls: type[_TSiniflandirici], yol: str | Path) -> _TSiniflandirici:
        """Diskte kayıtlı bir modeli joblib ile yükler.

        Args:
            yol: Kayıtlı model dosyasının yolu.

        Returns:
            Eğitilmiş durumda sınıf örneği.

        Raises:
            FileNotFoundError: Belirtilen yolda model dosyası yoksa.
        """
        kaynak = Path(yol)
        if not kaynak.exists():
            raise FileNotFoundError(f"Kayıtlı model bulunamadı: {kaynak}")

        veri = joblib.load(kaynak)
        nesne = cls(model_tipi=veri["model_tipi"])
        nesne.model = veri["model"]
        nesne.ozellikler = veri["ozellikler"]
        nesne.siniflar = veri["siniflar"]
        nesne.egitildi = veri["egitildi"]
        nesne.son_sonuc = veri.get("son_sonuc")
        return nesne


class TurSiniflandirici(_TabanSiniflandirici):
    """Biyolojik özelliklere göre canlı sınıfını tahmin eden sınıflandırıcı."""

    def __init__(self, model_tipi: str = "rf") -> None:
        """Seçilen algoritma tipine göre sınıflandırma modelini başlatır.

        Args:
            model_tipi: 'rf' (RandomForestClassifier) veya
                'knn' (StandardScaler + KNeighborsClassifier).

        Raises:
            ValueError: Desteklenmeyen bir model_tipi verilirse fırlatılır.
        """
        secim = model_tipi.strip().lower()
        if secim == "rf":
            self.model = RandomForestClassifier(
                n_estimators=100, random_state=42
            )
        elif secim == "knn":
            self.model = make_pipeline(
                StandardScaler(), KNeighborsClassifier(n_neighbors=3)
            )
        else:
            raise ValueError(
                f"Geçersiz model tipi: '{model_tipi}'. 'rf' veya 'knn' olmalıdır."
            )

        self._temel_alanlari_baslat(secim)

    def egit_ve_degerlendir(self, df: pd.DataFrame) -> dict[str, Any]:
        """Modeli eğitim verisiyle eğitir ve test verisi üzerinde değerlendirir.

        Args:
            df: Türlerin sınıf ve biyolojik özelliklerini içeren DataFrame.

        Returns:
            accuracy, precision, recall, f1, karma_matris, siniflar,
            y_test, y_pred ve cv_ort anahtarlarını içeren metrik sözlüğü.
        """
        self.ozellikler = ozellik_sutunlari(df)
        X = df[self.ozellikler]
        y = df["sinif"]
        self.siniflar = sorted(y.unique().tolist())

        try:
            X_egitim, X_test, y_egitim, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
        except ValueError:
            X_egitim, X_test, y_egitim, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )

        self.model.fit(X_egitim, y_egitim)
        self.egitildi = True
        y_pred = self.model.predict(X_test)

        try:
            cv_skorlar = cross_val_score(self.model, X, y, cv=3, scoring="accuracy")
        except ValueError:
            kf = KFold(n_splits=3, shuffle=True, random_state=42)
            cv_skorlar = cross_val_score(
                self.model, X, y, cv=kf, scoring="accuracy"
            )

        self.son_sonuc = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(
                precision_score(y_test, y_pred, average="macro", zero_division=0)
            ),
            "recall": float(
                recall_score(y_test, y_pred, average="macro", zero_division=0)
            ),
            "f1": float(
                f1_score(y_test, y_pred, average="macro", zero_division=0)
            ),
            "karma_matris": confusion_matrix(
                y_test, y_pred, labels=self.siniflar
            ),
            "siniflar": self.siniflar,
            "y_test": y_test.tolist(),
            "y_pred": y_pred.tolist(),
            "cv_ort": float(cv_skorlar.mean()),
        }
        return self.son_sonuc


class PantheriaSiniflandirici(_TabanSiniflandirici):
    """PanTHERIA veri setindeki ekolojik özelliklerden memeli takımını tahmin eder."""

    def __init__(self, model_tipi: str = "rf") -> None:
        """Seçilen algoritma ve medyan doldurma boru hattıyla modeli başlatır.

        Args:
            model_tipi: 'rf' (SimpleImputer + RandomForestClassifier) veya
                'knn' (SimpleImputer + StandardScaler + KNeighborsClassifier).

        Raises:
            ValueError: Desteklenmeyen bir model_tipi verilirse fırlatılır.
        """
        secim = model_tipi.strip().lower()
        if secim == "rf":
            self.model = make_pipeline(
                SimpleImputer(strategy="median"),
                RandomForestClassifier(n_estimators=100, random_state=42),
            )
        elif secim == "knn":
            self.model = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                KNeighborsClassifier(n_neighbors=3),
            )
        else:
            raise ValueError(
                f"Geçersiz model tipi: '{model_tipi}'. 'rf' veya 'knn' olmalıdır."
            )

        self._temel_alanlari_baslat(secim)

    def egit_ve_degerlendir(
        self,
        df: pd.DataFrame,
        min_ornek: int = 50,
        hedef_sutun: str = "MSW05_Order",
    ) -> dict[str, Any]:
        """Yeterli örneğe sahip sınıfları filtreler, modeli eğitir ve değerlendirir.

        Eksik değerler veri sızıntısını önlemek için Pipeline içindeki
        SimpleImputer(strategy="median") ile yalnızca eğitim verisinden öğrenilir.

        Args:
            df: PanTHERIA DataFrame nesnesi.
            min_ornek: Bir sınıfın eğitime dahil edilmesi için gereken en az tür sayısı.
            hedef_sutun: Tahmin edilecek taksonomik hedef sütun adı.

        Returns:
            accuracy, precision, recall, f1, karma_matris, siniflar,
            y_test, y_pred, cv_ort ve kullanilan_tur_sayisi içeren sözlük.
        """
        sayimlar = df[hedef_sutun].value_counts()
        gecerli_siniflar = sayimlar[sayimlar >= min_ornek].index
        filtreli_df = df[df[hedef_sutun].isin(gecerli_siniflar)].copy()

        self.ozellikler = pantheria_ozellik_sutunlari(filtreli_df)
        X = filtreli_df[self.ozellikler]
        y = filtreli_df[hedef_sutun].astype(str)
        self.siniflar = sorted(y.unique().tolist())

        try:
            X_egitim, X_test, y_egitim, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
        except ValueError:
            X_egitim, X_test, y_egitim, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )

        self.model.fit(X_egitim, y_egitim)
        self.egitildi = True
        y_pred = self.model.predict(X_test)

        try:
            cv_skorlar = cross_val_score(self.model, X, y, cv=3, scoring="accuracy")
        except ValueError:
            kf = KFold(n_splits=3, shuffle=True, random_state=42)
            cv_skorlar = cross_val_score(
                self.model, X, y, cv=kf, scoring="accuracy"
            )

        self.son_sonuc = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(
                precision_score(y_test, y_pred, average="macro", zero_division=0)
            ),
            "recall": float(
                recall_score(y_test, y_pred, average="macro", zero_division=0)
            ),
            "f1": float(
                f1_score(y_test, y_pred, average="macro", zero_division=0)
            ),
            "karma_matris": confusion_matrix(
                y_test, y_pred, labels=self.siniflar
            ),
            "siniflar": self.siniflar,
            "y_test": y_test.tolist(),
            "y_pred": y_pred.tolist(),
            "cv_ort": float(cv_skorlar.mean()),
            "kullanilan_tur_sayisi": len(filtreli_df),
        }
        return self.son_sonuc
