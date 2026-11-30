# HOP Zadanie 1 — Populačné optimalizačné algoritmy

Projekt v rámci predmetu «Heuristické optimalizačné procesy» (TUKE).  
**Téma 1:** Populačné optimalizačné algoritmy (*Populačné optimalizačné algoritmy*).

---

## Štruktúra projektu a rozdelenie úloh

```text
hop-assignment1/
├── algorithms/                     # [Roman Derkach] Implementácia algoritmov
│   ├── __init__.py
│   ├── base.py                     # Základná trieda Algorithm a dátová trieda OptimizationResult
│   ├── ga.py                       # Genetický algoritmus (Real-coded GA)
│   ├── pso.py                      # Optimalizácia rojom častíc (PSO)
│   └── de.py                       # Diferenciálna evolúcia (DE/rand/1/bin)
│
├── problems/                       # [Roman Didyk] Testovacie optimalizačné úlohy
│   ├── __init__.py
│   ├── base.py                     # Základná trieda Problem (minimalizačný kontrakt)
│   ├── sphere_problem.py           # Unimodálna funkcia Sphere
│   └── rastrigin_problem.py        # Multimodálna funkcia Rastrigin
│
├── experiments/                    # [Maksym Tropnikov] Experimenty a vizualizácia
│   ├── __init__.py                 # Export funkcií bežca a vizualizácie
│   ├── runner.py                   # Spúšťanie série experimentov (N >= 30) a výpočet metrík
│   └── plots.py                    # Tvorba konvergenčných grafov (mean ± std) a boxplotov
│
├── tests/                          # [Maksym Tropnikov] Automatizované testy
│   └── test_runner.py              # Smoke testy, kontrola schémy, reprodukovateľnosti a rýchlosti
│
├── results/                        # [Maksym Tropnikov] Priečinok pre vygenerované reporty a grafy
│   ├── summary_table.csv           # Súhrnná tabuľka vo formáte CSV
│   ├── summary_table.md            # Súhrnná tabuľka vo formáte Markdown
│   ├── convergence_Sphere.png      # Graf konvergencie (Sphere)
│   ├── convergence_Rastrigin.png   # Graf konvergencie (Rastrigin)
│   ├── boxplot_Sphere.png          # Boxplot finálnej hodnoty fitnes (Sphere)
│   └── boxplot_Rastrigin.png       # Boxplot finálnej hodnoty fitnes (Rastrigin)
│
├── main.py                         # [Maksym Tropnikov] Hlavný vstupný bod pre reprodukciu experimentov
├── requirements.txt                # Závislosti projektu (numpy, pandas, matplotlib, pytest)
├── AGENTS.md                       # Pokyny a pravidlá vývoja (pre Účastníka 3)
├── .gitignore                      # Ignorované dočasné súbory
└── README.md                       # Dokumentácia projektu, výsledky a rozdelenie rolí
```

---

## Úlohy členov tímu

- **Účastník 1 (Algoritmy):** Zodpovedá za modul `algorithms/` — implementácia populačných algoritmov (`GeneticAlgorithm`, `ParticleSwarmOptimization`, `DifferentialEvolution`), ktoré dedia zo základnej triedy `Algorithm`.
- **Účastník 2 (Testovacie úlohy):** Zodpovedá za modul `problems/` — implementácia testovacích úloh (`SphereProblem`, `RastriginProblem`), ktoré dedia zo základnej triedy `Problem`.
- **Účastník 3 (Experimenty a analytika):** Zodpovedá za moduly `experiments/`, `tests/test_runner.py`, `main.py` a ukladanie reportov/grafov do `results/` — realizácia série deterministických behov ($N \ge 30$), výpočet štatistických metrík (`Best`, `Worst`, `Mean`, `Std`, `Median`), vizualizácia konvergencie a spracovanie dokumentácie.

---

## Inštalácia a spustenie

### 1. Inštalácia závislostí
```bash
pip install -r requirements.txt
```

### 2. Spustenie celého experimentálneho procesu
```bash
python main.py
```
Skript podporuje voliteľné prepínače príkazového riadka:
```bash
python main.py --runs 30 --generations 100 --pop-size 50 --dimension 10 --seed 42 --output-dir results
```
Parametre:
- `--runs`: Počet nezávislých behov (predvolené: `30`);
- `--generations`: Počet generácií / iterácií `max_iter` (predvolené: `100`);
- `--pop-size`: Veľkosť populácie (predvolené: `50`);
- `--dimension`: Dimenzia optimalizačných úloh (predvolené: `10`);
- `--seed`: Základný seed generátora náhodných čísel pre zabezpečenie determinizmu (predvolené: `42`);
- `--output-dir`: Cieľový priečinok na uloženie tabuliek a grafov (predvolené: `results`);
- `--no-plots`: Prepínač na vynechanie generovania grafov (pre rýchle testovanie).

### 3. Spustenie automatizovaných testov
```bash
pytest -v
```

---

## Výsledky experimentov ($N=30$, $D=10$, Populácia $50$, Generácií $100$)

Experimenty boli vykonané v súlade s požiadavkami: $30$ nezávislých behov s plne reprodukovateľnými seedmi (`seed = base_seed + run_idx`).

### Súhrnná tabuľka metrík

| Algoritmus | Úloha | Best (min) | Worst (max) | Mean | Std | Median | Mean Time (s) | Mean Evals |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GA** | **Sphere** | $2.29 \times 10^{-4}$ | $2.70 \times 10^{-3}$ | $1.05 \times 10^{-3}$ | $6.23 \times 10^{-4}$ | $9.59 \times 10^{-4}$ | 0.072 | 5050 |
| **PSO** | **Sphere** | **$1.40 \times 10^{-7}$** | **$3.97 \times 10^{-6}$** | **$1.14 \times 10^{-6}$** | **$9.73 \times 10^{-7}$** | **$7.05 \times 10^{-7}$** | **0.012** | 5050 |
| **DE** | **Sphere** | $5.31 \times 10^{-1}$ | $2.79 \times 10^{0}$ | $1.58 \times 10^{0}$ | $4.86 \times 10^{-1}$ | $1.46 \times 10^{0}$ | 0.090 | 5050 |
| **GA** | **Rastrigin** | **$1.19 \times 10^{0}$** | **$8.43 \times 10^{0}$** | **$3.49 \times 10^{0}$** | **$1.85 \times 10^{0}$** | **$3.26 \times 10^{0}$** | 0.081 | 5050 |
| **PSO** | **Rastrigin** | $2.04 \times 10^{0}$ | $2.40 \times 10^{1}$ | $1.03 \times 10^{1}$ | $5.09 \times 10^{0}$ | $1.05 \times 10^{1}$ | **0.020** | 5050 |
| **DE** | **Rastrigin** | $4.98 \times 10^{1}$ | $7.88 \times 10^{1}$ | $6.34 \times 10^{1}$ | $6.71 \times 10^{0}$ | $6.31 \times 10^{1}$ | 0.097 | 5050 |

---

## Analýza a zhodnotenie výsledkov

1. **Úloha Sphere (unimodálna, hladká):**
   - **Jednoznačný víťaz — PSO**: algoritmus roja častíc dosiahol bezkonkurenčnú presnosť (priemerná hodnota fitnes $\sim 10^{-6}$, najlepšia hodnota $\approx 1.4 \times 10^{-7}$) a zároveň najvyššiu rýchlosť výpočtu (0.012 s na beh). Je to spôsobené absenciou lokálnych extrémov a efektívnym smerovaním častíc k spoločnému globálnemu minimu.
   - **GA** stabilne konvergoval k hodnotám rádovo $10^{-3} - 10^{-4}$.
   - **DE** pri základných parametroch ($F=0.8, CR=0.9$) a 100 generáciách vykazoval pomalšiu dynamiku konvergencie.

2. **Úloha Rastrigin (multimodálna s vysokým počtom lokálnych miním):**
   - **Najlepší výsledok dosiahol GA**: genetický algoritmus s reálnym kódovaním, turnajovým výberom, elitárstvom a gaussovskou mutáciou najlepšie odolával uviaznutiu v lokálnych minimách (priemerný fitnes $3.49$, najlepší $1.19$).
   - **PSO** bol výpočtovo výrazne rýchlejší (0.02 s), avšak vo viacerých behoch uviazol v suboptimálnych lokálnych minimách (priemerný fitnes $10.34$, najhorší $24.02$).
   - **DE** pri rozpočte 100 generácií nedokázal prekonať členitý terén funkcie (priemerný fitnes $63.43$).

3. **Reprodukovateľnosť a spoľahlivosť:**
   - Implementovaný proces zaručuje 100% determinizmus a reprodukovateľnosť výsledkov vďaka fixnému výpočtu seedov (`seed = base_seed + run_idx`).
   - Sada automatizovaných testov overuje schému údajov, správnosť štatistických vzorcov a rýchlosť behu (< 1 s).
