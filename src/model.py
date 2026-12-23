"""Tür sınıflandırma için makine öğrenmesi modeli eğitim ve tahmin modülü."""

from typing import Any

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


class TurSiniflandirici:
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

        self.model_tipi: str = secim
        self.ozellikler: list[str] = []
        self.siniflar: list[str] = []
        self.egitildi: bool = False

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

        return {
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


class PantheriaSiniflandirici:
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

        self.model_tipi: str = secim
        self.ozellikler: list[str] = []
        self.siniflar: list[str] = []
        self.egitildi: bool = False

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

        return {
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
