# Drzewo decyzyjne i SVM – klasyfikacja (NAI)

**Autorzy:** Jakub Kolad (s29741), Igor Czeczot (s36735)

## Opis

Porównujemy drzewo decyzyjne i SVM na dwóch datasetach. Miara jakości to **accuracy**, czyli odsetek poprawnie sklasyfikowanych obserwacji. Jako baseline używamy klasyfikatora, który zawsze przewiduje najczęstszą klasę ze zbioru treningowego.

## Datasety

- **Wine Quality (white)** – ocena wina w skali 3–9, 11 cech fizykochemicznych, problem wieloklasowy. Źródło: [UCI #186](https://archive.ics.uci.edu/dataset/186/wine+quality), lista datasetów: [Machine Learning Mastery](https://machinelearningmastery.com/standard-machine-learning-datasets/). Plik: `data/wine-quality/winequality-white.csv`. Surowy plik ma 4898 wierszy. Po usunięciu 937 duplikatów zostaje 3961 obserwacji. Liczności klas: 3 – 20, 4 – 153, 5 – 1175, 6 – 1788, 7 – 689, 8 – 131, 9 – 5.
- **Raisin** – odmiany rodzynek Kecimen i Besni, 7 cech morfologicznych (np. `Area`, `Eccentricity`), problem binarny. Źródło: [UCI #850](https://archive.ics.uci.edu/dataset/850/raisin). Plik: `data/raisin/Raisin_Dataset.csv`. 900 obserwacji, po 450 w każdej klasie, bez duplikatów.

## Uruchomienie

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python evaluate.py --dataset all    # wybór konfiguracji (3-krotna CV na zbiorze treningowym)
python classifier.py --dataset all  # modele końcowe, accuracy na zbiorze testowym
```

`--dataset` przyjmuje `wine`, `raisin` lub `all`. Dane są w repozytorium, więc program działa bez internetu. Wyniki trafiają do `output/<zbiór>/`.

Skrypty nie zapisują logów, więc logi zapisujemy ręcznie:

```bash
mkdir -p logs
python evaluate.py --dataset all 2>&1 | tee logs/evaluate_all.log
python classifier.py --dataset all 2>&1 | tee logs/classifier_all.log
```

Jeśli zmienisz listy konfiguracji w `evaluate.py`, uruchom go ponownie. Skrypt sprawdzi, czy `MODEL_CONFIGS` w `classifier.py` zgadza się z wybranymi konfiguracjami. Jeśli nie, zaktualizuj `MODEL_CONFIGS` ręcznie.

## Pliki

| Plik | Opis |
|---|---|
| `data_loader.py` | Wczytanie CSV, usunięcie duplikatów, podział 80/20 (stratyfikowany). |
| `evaluate.py` | Porównanie konfiguracji drzewa i SVM przez 3-krotną CV na zbiorze treningowym, wybór najlepszej, wykres eksploracyjny. Nie używa zbioru testowego. |
| `classifier.py` | Modele końcowe (`MODEL_CONFIGS`), accuracy na zbiorze testowym, baseline, macierze pomyłek, przykładowe predykcje. |
| `output/<zbiór>/evaluate.csv` | Wyniki CV wszystkich konfiguracji. Kolumna `selected` oznacza wybraną konfigurację. |
| `output/<zbiór>/classifier.csv` | Accuracy na zbiorze testowym. |
| `output/<zbiór>/exploratory_plots.png` | Rozkład klas i wykres rozrzutu dwóch oryginalnych cech. |
| `logs/` | Wyjścia obu skryptów dla `--dataset all`. |

## Wyniki

### Wybór konfiguracji

Konfiguracja z najwyższą średnią accuracy z 3-krotnej CV została wybrana osobno dla każdego datasetu i modelu. Pełna lista jest w `output/<zbiór>/evaluate.csv`.

| Zbiór | Model | Wybrane parametry | Accuracy CV |
|---|---|---|---:|
| Wine | Drzewo | `criterion=gini`, `max_depth=3` | 0.5224 |
| Wine | SVM | `kernel=rbf`, `C=1`, `gamma=scale` | 0.5597 |
| Raisin | Drzewo | `criterion=gini`, `max_depth=3` | 0.8514 |
| Raisin | SVM | `kernel=rbf`, `C=0.1`, `gamma=scale` | 0.8681 |

Przeszukane konfiguracje:

- **Drzewo** (10 konfiguracji): `criterion` ∈ {gini, entropy}, `max_depth` ∈ {3, 5, 8, 12, None}. `None` oznacza, że głębokość nie jest jawnie ograniczona.
- **SVM** (13 konfiguracji): kernel linear (C=1); poly (C=1, degree 2, 3, 4, gamma=scale, coef0=1); rbf (C ∈ {0.1, 1, 10, 100} z gamma=scale, C=1 z gamma ∈ {0.01, 0.1, 1}, C=10 z gamma=0.1); sigmoid (C=1, gamma=scale, coef0=0).

### Accuracy na zbiorze testowym

| Zbiór | Baseline | Drzewo | SVM |
|---|---:|---:|---:|
| Wine | 0.4515 | 0.5120 | 0.5536 |
| Raisin | 0.5000 | 0.8722 | 0.8722 |

Zbiór testowy nie był używany do wyboru konfiguracji. Przy 180 obserwacjach w Raisin jedna poprawna lub błędna predykcja zmienia accuracy o ok. 0.56 p.p., więc małe różnice między modelami nie są istotne.

Macierze pomyłek są w `logs/classifier_all.log`.

## Wnioski

- **Raisin:** drzewo i SVM mają tę samą accuracy na zbiorze testowym (0.8722, czyli 157 z 180 poprawnych). Oba są wyraźnie lepsze od baseline (0.5000).
- **Wine:** zadanie jest trudniejsze. SVM ma 0.5536, drzewo 0.5120, a baseline 0.4515. Większość błędów to pomyłki między sąsiednimi ocenami (5 i 6, 6 i 7). Klasy 3, 4, 8 i 9 są rzadkie i prawie nigdy nie są trafnie przewidywane. Na przykład SVM poprawnie klasyfikuje 0 z 26 obserwacji klasy 8.
- **Dlaczego Wine jest trudniejszy:** ma 7 klas zamiast 2, a klasy są silnie niezbalansowane (klasa 6 to ok. 45% danych). Przewaga nad baseline jest tu niewielka (ok. 10 punktów procentowych, przy Raisin ok. 37).
- **Głębokość drzewa:** przy `criterion=gini` accuracy CV spada monotonicznie wraz ze wzrostem `max_depth` na obu zbiorach (Wine: 0.5224 dla 3, 0.4407 dla None; Raisin: 0.8514 dla 3, 0.8069 dla None). Taki spadek jest zgodny z overfittingiem, ale sam go nie dowodzi, bo nie mierzyliśmy błędu na zbiorze treningowym. Dla entropii spadek jest mniej regularny, ale przy `max_depth=None` wynik też jest najniższy (Wine 0.4372, Raisin 0.8208).

## Wine Quality – porównanie wyników

Ze względu na stosunkowo niską accuracy dla Wine Quality sprawdziliśmy wyniki innej implementacji wykorzystującej ten sam dataset: [Joengelmann/Wine-Analysis](https://github.com/Joengelmann/Wine-Analysis).

| Model | Wine-Analysis (CV) | Nasz wynik (CV) | Nasz wynik (test) |
|---|---:|---:|---:|
| SVM | 0.5556 | 0.5597 | 0.5536 |
| Drzewo | 0.5411 | 0.5224 | 0.5120 |

Wyniki są zbliżone, szczególnie w przypadku SVM, gdzie obie implementacje osiągają około 55–56% accuracy.
Sugeruje to, że niska skuteczność wynika przynajmniej częściowo z trudności samego datasetu.

## Ograniczenia

- Wyniki zależą od jednego podziału danych (`random_state=42`) i jednej 3-krotnej CV. Nie szacowaliśmy niepewności wyboru.
- Różnice między konfiguracjami są często mniejsze od odchylenia standardowego CV (kolumna `cv_accuracy_std` w `evaluate.csv`). Nie robiliśmy testów statystycznych, więc nie wiemy, czy różnice są istotne.
- Zbiór Wine jest niezbalansowany. Baseline osiąga 0.4515, po prostu przewidując klasę 6.
- Siatka hiperparametrów jest mała i nie była przeszukiwana wyczerpująco. Parametrów `min_samples_split`, `min_samples_leaf` ani innych wartości `coef0` nie badaliśmy.
- Raisin jest wczytywany z lokalnego pliku CSV. Liczby obserwacji, cech i klas zgadzają się z opisem UCI, ale nie porównywaliśmy pliku bajt po bajcie z oryginalnym archiwum.
