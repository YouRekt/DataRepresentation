# Wykrywanie spamu SMS: wpływ przetwarzania danych na jakość predykcji

Projekt z przedmiotu Reprezentacja Danych. Temat 4: **SMS Spam Collection** (klasy `ham` / `spam`).
Metryka główna: **F1 dla klasy spam**; dodatkowo precision i recall spamu, macro-F1, PR-AUC.

## Dane

| | |
|---|---|
| Zbiór | SMS Spam Collection v.1, UCI Machine Learning Repository, id 228 |
| Źródło | https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip |
| Plik | `SMSSpamCollection`, SHA-256 `7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d` |
| Pobrano | 2026-10-29 |
| Licencja | CC BY 4.0 (UCI). Autorzy: T. A. Almeida, J. M. Gómez Hidalgo |
| Cytowanie | Almeida, T.A., Gómez Hidalgo, J.M., Yamakami, A. *Contributions to the Study of SMS Spam Filtering: New Collection and Results.* DocEng 2011 |

Surowy plik nie jest w repozytorium. `smsspam.data.download()` pobiera go i odrzuca każdą kopię o innej sumie SHA-256.
Identyfikator rekordu `id` to numer linii (od 0) w oryginalnym pliku.

## Odtworzenie

```bash
uv sync
# EDA, bliskie duplikaty, podział i wykresy (albo otwórz notebook w PyCharm / `uv run jupyter lab`)
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
tectonic reports/milestone1/slides.tex   # slajdy Beamer -> reports/milestone1/slides.pdf
# B0, B1, warianty P1-P3, bootstrap, literówki -> results/ (Milestone 2)
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/02_baselines.ipynb
tectonic reports/milestone2/slides.tex
# P1-P4 + połączenia, CV 5×5, cel biznesowy i koszty, model M (Milestone 3);
# pierwsze uruchomienie pobiera dwa encodery z Hugging Face (~220 MB)
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/03_comparison.ipynb
tectonic reports/milestone3/slides.tex
```

Podział jest zamrożony: ponowne uruchomienie notebooka sprawdza, że wychodzi identyczny, i nie nadpisuje pliku.

## Podział danych (zamrożony)

- Brak oficjalnego podziału, więc 70/15/15 (train/val/test) ze stratyfikacją po etykiecie, **seed 42**.
- Dokładne i bliskie duplikaty są grupowane i zawsze trafiają do tej samej części
  (`StratifiedGroupKFold`, 20 foldów: 3 test, 3 val, 14 train).
- Bliski duplikat: cosinus TF-IDF n-gramów znakowych 3-5 (`char_wb`) ≥ 0,7; składowe spójne grafu tworzą grupy.
  Wektoryzator do tej kontroli widzi wszystkie teksty, ale nie etykiety. To kontrola podziału, nie cecha modelu.
- Wynik: `data/splits/split_seed42.csv` (`id, label, split, dup_group, text_sha1`) oraz
  `data/splits/split_seed42.meta.json` (liczebności, konfiguracja, wersje bibliotek, kontrola przecieku).
- Wszystkie warianty (B0, B0r, B1, P1-P4, M, L) oceniamy na tych samych rekordach testowych.

Konfiguracja: `configs/data.toml`.

## Struktura

```
configs/data.toml        źródło danych, seed, proporcje, próg bliskich duplikatów
configs/experiments.toml ustawienia B1, siatka C, bootstrap, literówki, CV, koszty błędów, model M
notebooks/01_eda.ipynb   EDA, bliskie duplikaty, podział, kontrola przecieku, hipotezy (Milestone 1)
notebooks/02_baselines.ipynb  B0, B1, P1-P3 i połączenia, bootstrap, podzbiory testu, literówki (Milestone 2)
notebooks/03_comparison.ipynb  P1-P4 i połączenia, CV 5×5, koszty, model M, uwagi prowadzącego (Milestone 3)
smsspam/baseline.py      wspólny pipeline B1 (TF-IDF + regresja logistyczna)
smsspam/preprocess.py    warianty przetwarzania P1-P4
smsspam/rules.py         B0r: reguła z czterech znaczników z EDA (telefon, kwota, kod krótki, URL)
smsspam/evaluate.py      metryki, próg z walidacji (F1 albo koszt), bootstrap sparowany
smsspam/typos.py         kontrolowane literówki do testu odporności
results/                 predykcje (id, etykieta, wynik), tabele wyników, meta z czasami i sprzętem
smsspam/data.py          pobranie + weryfikacja SHA-256, wczytanie, złączenie z podziałem
smsspam/patterns.py      wzorce (telefon, kod krótki, kwota, URL, ...) dla EDA i wariantów P
data/splits/             zamrożony podział (commitowany)
reports/milestone1/      wykresy, notatka z hipotezami, slajdy
reports/milestone2/      slajdy, notatka dla zespołu, wykres ΔF1
reports/milestone3/      slajdy (podsumowanie M1-M3, cel biznesowy), notatka, objaśnienie slajdów, wykresy
```

## Narzędzia generatywne

Część kodu i dokumentacji przygotowano z pomocą Claude Code (Anthropic). Zespół zweryfikował kod, wyniki i źródła.
