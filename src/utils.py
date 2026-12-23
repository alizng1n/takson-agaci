"""Kullanıcı etkileşimi ve terminal biçimlendirme yardımcı fonksiyonları."""


def tam_sayi_al(mesaj: str, alt: int | None = None, ust: int | None = None) -> int:
    """Kullanıcıdan geçerli ve sınırlar içinde bir tam sayı alana kadar sorar.

    Args:
        mesaj: Kullanıcıya gösterilecek girdi istemi.
        alt: İzin verilen en küçük tam sayı (dahil). None ise alt sınır yoktur.
        ust: İzin verilen en büyük tam sayı (dahil). None ise üst sınır yoktur.

    Returns:
        Kullanıcının girdiği geçerli tam sayı.
    """
    while True:
        girdi = input(mesaj).strip()
        try:
            deger = int(girdi)
        except ValueError:
            print("Hata: Lütfen geçerli bir tam sayı giriniz.")
            continue

        if alt is not None and deger < alt:
            print(f"Hata: Değer en az {alt} olmalıdır.")
            continue
        if ust is not None and deger > ust:
            print(f"Hata: Değer en fazla {ust} olmalıdır.")
            continue

        return deger


def evet_hayir_al(mesaj: str) -> int:
    """Kullanıcıdan evet/hayır yanıtı alır ve 1 veya 0 döndürür.

    Kabul edilen değerler: 'e', 'evet', '1' (1 döner) ve
    'h', 'hayır', 'hayir', '0' (0 döner).

    Args:
        mesaj: Kullanıcıya gösterilecek soru metni.

    Returns:
        Evet için 1, hayır için 0.
    """
    evet_degerleri = {"e", "evet", "1"}
    hayir_degerleri = {"h", "hayır", "hayir", "0"}

    while True:
        yanit = input(mesaj).strip().casefold()
        if yanit in evet_degerleri:
            return 1
        if yanit in hayir_degerleri:
            return 0
        print("Hata: Lütfen 'e' (evet/1) veya 'h' (hayır/0) şeklinde yanıt veriniz.")


def baslik_yazdir(metin: str) -> None:
    """Terminalde şık ve okunaklı bir bölüm başlığı yazdırır.

    Args:
        metin: Başlık olarak yazdırılacak metin.
    """
    temiz_metin = metin.strip()
    genislik = max(len(temiz_metin) + 8, 50)
    cizgi = "=" * genislik
    print(f"\n{cizgi}")
    print(temiz_metin.center(genislik))
    print(f"{cizgi}")
