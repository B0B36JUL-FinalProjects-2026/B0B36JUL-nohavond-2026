# Srovnání point-estimate a pravděpodobnostních modelů ve Flux.jl

## Zadání

Porovnat alespoň 3 metody strojového učení ve Flux.jl. Nejprve jako klasické
modely s bodovým odhadem (point-estimate), poté rozšířit vybrané z nich
o pravděpodobnostní výstup, který zahrnuje odhad nejistoty predikce.

## Požadavky

- Srovnat alespoň 3 metody a vybrané rozšířit o predikci nejistoty.
- Implementovat alespoň 3 metriky, na kterých se modely porovnají. Některé
  metriky dávají smysl jen pro point-estimate modely, jiné jen pro
  pravděpodobnostní.
- Ke vhodným metrikám zkusit i odpovídající loss funkce při tréninku (kde to
  dává smysl).
- Využít multiple dispatch při evaluaci, a to na typu výstupu modelu
  i na typu metriky.
- Udržet kód přehledný a modulární. Modely se skládají z existujících vrstev
  Flux.jl, takže důraz je na struktuře kódu a využití dispatche.

## Data a úloha

Data jsou katalog zemětřesení [USGS](https://earthquake.usgs.gov/fdsnws/event/1/)
pro oblast kolem Japonska (24–46° s. š., 122–148° v. d.) v letech 1990–2025.
Po vyčištění zůstanou jen zemětřesení s magnitudem **ostře větším než 5.0**.

Z každých `k = 10` po sobě jdoucích událostí (čas od předchozí události, poloha,
hloubka, magnitudo) se predikuje jeden ze dvou cílů (typ `AbstractTarget`):
magnitudo následující události (`Magnitude()`), nebo čas do ní (`TimeToNext()`). Okna se tvoří
nad celým katalogem a teprve potom se chronologicky dělí na trénovací (70 %),
validační (15 %) a testovací (15 %) část.

## Modely a metriky

| Model | Bodový odhad | S nejistotou |
|---|---|---|
| `MeanBaseline` | průměr trénovacích magnitud | empirické rozdělení (`SampleHead`) |
| `RandomForest` | průměr stromů | predikce jednotlivých stromů (`SampleHead`) |
| `GaussianProcessModel` | posteriorní střední hodnota | prediktivní normální rozdělení (`GaussianHead`) |
| `MLP` | MSE loss | normální rozdělení, NLL loss (`GaussianHead`) |
| `LSTMModel` (+ `TemporalAttention`) | MSE loss | normální rozdělení, NLL loss (`GaussianHead`) |

Metriky: `MAE`, `RMSE`, `CRPS`, `NLL` a `Coverage` (pokrytí intervalu).
`evaluate(metrika, predikce, y)` se vybírá podle typu metriky i typu predikce
(`PointPrediction`, `SamplePrediction`, `GaussianPrediction`). Pokud metrika
pro daný typ nedává smysl, vrací `missing`.

## Výsledky

### Magnitudo následující události

Souhrn všech modelů na testovacích datech (`results/magnitude/summary.txt`, `figures/magnitude/summary.png`):

| Model | MAE | RMSE | CRPS | NLL | Pokrytí 90 % |
|---|---|---|---|---|---|
| Baseline (průměr) | 0.310 | 0.398 | 0.310 | – | – |
| Baseline (rozdělení) | 0.308 | 0.397 | **0.196** | – | 0.971 |
| Random Forest | 0.317 | 0.403 | 0.317 | – | – |
| Random Forest + nejistota | 0.317 | 0.403 | 0.205 | – | 0.777 |
| Gaussovský proces (GP) | 0.314 | 0.402 | 0.314 | – | – |
| GP + nejistota | 0.314 | 0.402 | 0.218 | 0.515 | 0.949 |
| MLP | 0.307 | 0.399 | 0.307 | – | – |
| MLP + nejistota | 0.306 | 0.397 | 0.212 | 0.505 | 0.933 |
| LSTM | 0.307 | 0.397 | 0.307 | – | – |
| LSTM + nejistota | **0.304** | **0.396** | 0.211 | **0.494** | 0.937 |

![Souhrn modelů](figures/magnitude/summary.png)

- **Pravděpodobnostní predikce se vyplatí.** Všechny modely s nejistotou mají
  CRPS kolem 0.20–0.22, bodové kolem 0.31 (u bodové predikce je CRPS rovno MAE).
- **Kalibrace se liší.** MLP, LSTM a GP s normálním rozdělením mají pokrytí 90%
  intervalu blízko nominální hodnoty (93–95 %). Random Forest má intervaly
  příliš úzké (78 %), protože rozptyl mezi stromy vyjadřuje jen nejistotu odhadu
  průměru, ne náhodnost samotného magnituda. Baseline má intervaly naopak
  zbytečně široké (97 %).
- **Žádný model nepřekonal baseline.** Nejnižší CRPS má rozdělení magnitud
  z trénovacích dat, které vstupní okno vůbec nepoužívá. Rozdíly v MAE mezi
  modely jsou v řádu setin. Z předchozích událostí se tedy modely nenaučily
  nic, co by predikci magnituda zlepšilo. Vysvětluje to Gutenbergův–Richterův zákon.

#### Gutenbergův–Richterův zákon

Empirický zákon seismologie popisuje, kolik zemětřesení s magnitudem alespoň
`M` v dané oblasti nastane:

```
log10 N(≥ M) = a − b·M,      b ≈ 1
```

Zvýšení magnituda o 1 tedy znamená zhruba desetkrát méně událostí. Ekvivalentně:
magnitudo nad prahem `Mmin` má **exponenciální rozdělení** s parametrem
`β = b·ln 10 ≈ 2.3`, nezávisle na tom, co se dělo předtím. Velikost příštího
zemětřesení se podle současného poznání předpovědět nedá. Dá se předpovědět
spíš *kdy a kde* budou otřesy (např. dotřesy po velkém zemětřesení), ale
ne *jak silné*.

Na stažených datech zákon platí velmi přesně (3 681 událostí s M ≥ 5.1):

| M ≥ | 5.1 | 5.6 | 6.1 | 6.6 | 7.1 |
|---|---|---|---|---|---|
| počet událostí | 3681 | 1153 | 361 | 101 | 32 |

Každé zvýšení o 0.5 sníží počet asi 3.2× (= 10^0.5). Odhad metodou
maximální věrohodnosti (Aki–Utsu, s korekcí na zaokrouhlení na 0.1) dává
**b = 1.02**.

Zákon zároveň určuje, jaké nejlepší MAE lze čekat bez jakékoli informace
o vstupu: u exponenciálního rozdělení je střední absolutní odchylka od mediánu
`ln 2 / β ≈ 0.295`. Na datech vychází 0.296. Modely na testu dosahují MAE
0.307–0.317, tedy prakticky této teoretické hranice, a lepší být nemohou,
pokud magnitudo na minulých událostech nezávisí.

Projekt proto slouží hlavně jako srovnání metod a jejich odhadu nejistoty.
Úloha, kde modely baseline překonat můžou, má jiný cíl, například čas do další
události (viz níže) nebo počet událostí v následujícím období. Na nich se
shlukování dotřesů projevuje.

### Čas do další události

Druhý cíl (`TimeToNext()`, výsledky v `results/time_to_next/`) je `log1p`
počtu dní mezi poslední událostí okna a následující událostí. Vstupní okna
jsou stejná jako u magnituda. Na rozdíl od magnituda tento cíl na minulosti
závisí: po silném zemětřesení přichází dotřesy rychle za sebou (Omoriho zákon),
v klidném období jsou rozestupy dlouhé.

| Model | MAE | RMSE | CRPS | NLL | Pokrytí 90 % |
|---|---|---|---|---|---|
| Baseline (průměr) | 0.820 | 0.970 | 0.820 | – | – |
| Baseline (rozdělení) | 0.820 | 0.971 | 0.561 | – | 0.895 |
| Random Forest | **0.693** | **0.841** | 0.693 | – | – |
| Random Forest + nejistota | **0.693** | **0.841** | **0.471** | – | 0.788 |
| Gaussovský proces (GP) | 0.740 | 0.886 | 0.740 | – | – |
| GP + nejistota | 0.740 | 0.886 | 0.511 | 1.353 | 0.866 |
| MLP | 0.716 | 0.860 | 0.716 | – | – |
| MLP + nejistota | 0.717 | 0.863 | 0.494 | **1.262** | 0.889 |
| LSTM | 0.704 | 0.856 | 0.704 | – | – |
| LSTM + nejistota | 0.718 | 0.865 | 0.493 | 1.274 | 0.909 |

![Souhrn modelů – čas do další události](figures/time_to_next/summary.png)

- **Všechny modely překonaly baseline.** Random Forest snížil MAE o 15 %
  a CRPS o 16 %, sítě CRPS o 12 % a GP o 9 %.
- **Modely poznají sérii dotřesů.** Během ní predikce klesne téměř na nulu
  (další událost do několika hodin), v klidném období se vrací k průměru
  (viz `figures/time_to_next/random_forest.png`).
- **Normální rozdělení sedí hůř než u magnituda.** Rozdělení cíle je zešikmené
  (hodně hodnot u nuly). Pokrytí 90% intervalu je 87–91 %, uprostřed rozdělení
  intervaly pokrývají méně, než by měly. Lépe by se hodilo např. log-normální
  nebo gamma rozdělení.

### Grafy jednotlivých modelů

Grafy pro magnitudo, stejné grafy pro čas do další události jsou
ve `figures/time_to_next/`.

Vlevo je u sítí průběh tréninku (NLL na trénovacích a validačních datech),
u Random Forestu a GP skutečné vs. predikované magnitudo. Vpravo je predikce
s 90% intervalem pro posledních 200 událostí testu.

**Random Forest**

![Random Forest](figures/magnitude/random_forest.png)

**Gaussovský proces**

![Gaussovský proces](figures/magnitude/gp.png)

GP (GaussianProcesses.jl) má konstantní střední hodnotu a squared exponential
jádro nad flattened okny. Hyperparametry se volí maximalizací marginální
věrohodnosti. Naučený rozptyl šumu (σ ≈ 0.38) je mnohem větší než rozptyl
signálu (≈ 0.22), takže predikce se drží blízko průměru a téměř celá nejistota
je šum. Varianta s vlastní délkovou škálou pro každý příznak (`ard = true`)
se trénuje asi 9 minut místo 10 sekund a na validačních datech vychází mírně
hůř, proto je výchozí jedna společná škála. Přesný GP má složitost O(n³),
na ~2 600 trénovacích oknech to ještě nevadí.

**Regularizace sítí.** Sítě mají přes 5 000 parametrů na ~2 600 trénovacích oken,
takže se bez regularizace rychle přeučí: u magnituda validační NLL rostla už od
5. epochy a MLP vycházelo hůř než konstantní normální rozdělení (val NLL 0.54
proti 0.50). Na validačních datech jsem porovnal weight decay (AdamW), dropout,
menší sítě a delší trénink. Pomohl jen **dropout 0.3** spolu s delším tréninkem
(až 100 epoch, váhy se berou z epochy s nejnižší validační loss). Weight decay
neměl měřitelný vliv. Gradient se navíc ořezává na normu 1, což odstranilo
skoky trénovací loss u LSTM. Na čase do další události klesla testová CRPS
u MLP z 0.508 na 0.494 a u LSTM z 0.516 na 0.493.

Trénovací loss zůstává výrazně nižší než validační i po regularizaci. Částečně
jde o přeučení, hlavně ale o rozdíl mezi obdobími: trénovací část obsahuje sérii
dotřesů po Tóhoku 2011 (26 % trénovacích oken), validační a testovací období jsou
klidnější (viz notebook, oddíl 9). Absolutní hodnota NLL sama o sobě nic neříká,
je potřeba ji srovnat s konstantním normálním rozdělením (průměr a rozptyl
trénovacích dat). To má v tabulkách výše NLL 0.50 u magnituda a 1.39 u času.
Loss v grafech tréninku je počítaná na standardizovaném cíli a bez konstanty
log √(2π), proto má jinou stupnici než sloupec NLL.

**MLP**

![MLP](figures/magnitude/mlp.png)

**LSTM**

![LSTM](figures/magnitude/lstm.png)

## Instalace

Je potřeba Julia 1.13 nebo novější.

```bash
git clone git@github.com:B0B36JUL-FinalProjects-2026/B0B36JUL-nohavond-2026.git
cd B0B36JUL-nohavond-2026
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=scripts -e 'using Pkg; Pkg.instantiate()'
```

Balíček (`src/`) má vlastní prostředí v kořeni repozitáře. Skripty ve složce
`scripts/` mají navíc vlastní prostředí s balíčky pro grafy a ukládání
(CairoMakie, JLD2).

## Spuštění

Všechny příkazy se spouštějí z kořene repozitáře.

**1. Stažení dat** (uloží se do `data/japan_usgs.csv`, složka není v gitu):

```bash
julia --project=. scripts/download_data.jl
```

**2. Trénink jednotlivých modelů.** Každý skript natrénuje bodovou variantu
i variantu s nejistotou, vypíše tabulku metrik a uloží výsledky. Argument
skriptu volí cíl predikce: `magnitude` (výchozí) nebo `time_to_next`
(stačí i `time`):

```bash
julia --project=scripts scripts/train_baseline.jl time_to_next
julia --project=scripts scripts/train_forest.jl time_to_next
julia --project=scripts scripts/train_gp.jl time_to_next
julia --project=scripts scripts/train_mlp.jl time_to_next
julia --project=scripts scripts/train_lstm.jl time_to_next
```

**3. Souhrnné srovnání** všech natrénovaných modelů pro daný cíl (tabulka
obou částí dat, graf CRPS a kalibrace intervalů):

```bash
julia --project=scripts scripts/compare.jl time_to_next
```

**Vše najednou.** Kroky 2 a 3 pro oba cíle (nebo jen pro cíle uvedené
v argumentech) spustí:

```bash
julia --project=scripts scripts/run_all.jl
```

Výstupy každého cíle jsou ve vlastní podsložce `<cíl>` (`magnitude`,
`time_to_next`):

- `results/<cíl>/<model>.txt` a `results/<cíl>/summary.txt`: tabulky metrik,
- `results/<cíl>/<model>.jld2`: predikce na validačních a testovacích datech,
- `models/<cíl>/<model>.jld2`: natrénované modely, jen lokálně (složka není
  v gitu); neuronové sítě se ukládají jen jako `Flux.state` a parametry
  škálování (viz `model_state` a `load_state!`),
- `figures/<cíl>/*.png`: grafy.

Uloženou síť lze obnovit takto (hyperparametry musí odpovídat tréninku):

```julia
using EarthquakePredictionJapan, JLD2
saved = load("models/magnitude/lstm.jld2", "gauss_model")
model = load_state!(LSTMModel(head = GaussianHead(), hidden = 64, dense = 32, dropout = 0.3), saved)
```

## Průzkum dat (Jupyter notebook)

`notebooks/data_analysis.ipynb` prochází katalog a zdůvodňuje volby projektu:
výřez a příznaky, práh M > 5.0, Gutenbergův–Richterův zákon, shlukování a Omoriho
zákon, volbu okna k = 10 a chronologické dělení. Notebook je uložený i s výstupy,
takže jde číst rovnou na GitHubu.

Spuštění (Julia kernel přes IJulia, notebook má vlastní prostředí `notebooks/`):

```bash
julia --project=notebooks -e 'using Pkg; Pkg.instantiate(); using IJulia; installkernel("Julia", "--project=@.")'
jupyter lab notebooks/data_analysis.ipynb      # nebo: julia --project=notebooks -e 'using IJulia; notebook(dir="notebooks")'
```

Zdrojem notebooku je `notebooks/build_notebook.py` (lepší diff v gitu). Po jeho
úpravě: `python3 notebooks/build_notebook.py` a pak
`jupyter nbconvert --to notebook --execute --inplace notebooks/data_analysis.ipynb`.

## Použití z REPL

```julia
using EarthquakePredictionJapan

windows = make_windows(load_catalog(); k = 10, target = TimeToNext())  # nebo Magnitude()
data = chronological_split(windows)

model = fit!(MLP(head = GaussianHead()), data.train; val = data.val)
p = predict(model, data.test)
evaluate(CRPS(), p, data.test.y)
evaluate(Coverage(0.9), p, data.test.y)
```

## Testy

```julia
julia --project=. -e 'using Pkg; Pkg.test()'
```

Testy se spouštějí i automaticky na GitHubu po každém pushi (GitHub Actions).
Součástí testů je kontrola kvality balíčku pomocí [Aqua.jl](https://github.com/JuliaTesting/Aqua.jl).

## Struktura repozitáře

```
.
├── Project.toml                 závislosti balíčku
├── README.md
├── LICENSE
├── src/
│   ├── EarthquakePredictionJapan.jl   hlavní modul, exporty
│   ├── data/
│   │   ├── load.jl              načtení a vyčištění katalogu USGS
│   │   ├── windows.jl           klouzavá okna (WindowedData), cíle predikce
│   │   ├── split.jl             chronologické dělení train / val / test
│   │   └── scaling.jl           standardizace příznaků
│   ├── models/
│   │   ├── interface.jl         AbstractQuakeModel, hlavy (Point/Sample/GaussianHead)
│   │   ├── baseline.jl          MeanBaseline
│   │   ├── forest.jl            RandomForest
│   │   ├── gp.jl                GaussianProcessModel
│   │   ├── network.jl           NetworkModel, NetworkState, ukládání sítí
│   │   ├── mlp.jl               MLP
│   │   ├── lstm.jl              LSTMModel
│   │   └── attention.jl         TemporalAttention
│   ├── predictions.jl           typy predikcí, point a interval
│   ├── metrics.jl               metriky a evaluate
│   ├── losses.jl                loss funkce pro jednotlivé hlavy
│   └── train_flux.jl            trénovací smyčka neuronových sítí
├── scripts/                     vlastní Project.toml (CairoMakie, JLD2)
│   ├── download_data.jl         stažení katalogu USGS
│   ├── common.jl                příprava dat, tabulky, ukládání
│   ├── plots.jl                 společné grafy
│   ├── train_baseline.jl
│   ├── train_forest.jl
│   ├── train_gp.jl
│   ├── train_mlp.jl
│   ├── train_lstm.jl
│   ├── compare.jl               souhrnné srovnání všech modelů
│   └── run_all.jl               trénink a srovnání pro oba cíle
├── results/
│   ├── magnitude/               cíl: magnitudo následující události
│   │   ├── <model>.txt          tabulka metrik jednoho trénovacího skriptu
│   │   ├── <model>.jld2         predikce na val a testu (vstup pro compare.jl)
│   │   └── summary.txt          souhrnná tabulka všech modelů
│   └── time_to_next/            cíl: čas do následující události (stejné soubory)
├── figures/
│   ├── magnitude/               random_forest, gp, mlp, lstm a summary.png
│   └── time_to_next/            totéž pro čas do další události
├── notebooks/                   vlastní Project.toml (IJulia, CairoMakie, StatsBase)
│   ├── data_analysis.ipynb      průzkum dat a zdůvodnění voleb projektu
│   └── build_notebook.py        zdroj notebooku
├── test/                        vlastní Project.toml
│   ├── runtests.jl
│   ├── test_data.jl
│   ├── test_models.jl
│   └── data/sample_usgs.csv     malý vzorek katalogu pro testy
├── .github/workflows/CI.yml     testy na GitHub Actions
├── data/                        stažený katalog (jen lokálně, není v gitu)
└── models/                      natrénované modely (jen lokálně, není v gitu)
```

## Licence

Viz soubor [LICENSE](LICENSE).
