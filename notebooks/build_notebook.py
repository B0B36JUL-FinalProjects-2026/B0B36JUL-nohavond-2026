"""Sestaví notebooks/data_analysis.ipynb z buněk níže.

Notebook se needituje ručně, ale tady (jednodušší diff v gitu). Po úpravě:

    python3 notebooks/build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/data_analysis.ipynb
"""

import json
from pathlib import Path

CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


# ---------------------------------------------------------------------------
md(r"""
# Průzkum dat: zemětřesení v okolí Japonska (USGS, 1990–2025)

Notebook prochází katalog `data/japan_usgs.csv`, ze kterého projekt učí modely,
a zdůvodňuje rozhodnutí, která se v projektu udělala:

1. **jaká data a jaká oblast** – kde zemětřesení vznikají a proč příznaky obsahují polohu a hloubku,
2. **proč práh M > 5.0** – úplnost katalogu a smíšené typy magnitud,
3. **proč se magnitudo předpovědět nedá** – Gutenbergův–Richterův zákon,
4. **proč se dá předpovědět čas do další události** – shlukování a Omoriho zákon,
5. **proč okno posledních k = 10 událostí a chronologické dělení dat**.

Data stáhneš skriptem `julia --project=. scripts/download_data.jl` (z kořene repozitáře).
""")

code(r"""
using Pkg
Pkg.activate(@__DIR__)
Pkg.instantiate()

using EarthquakePredictionJapan
using CSV, DataFrames, Dates, Statistics, StatsBase, Printf
using CairoMakie
CairoMakie.activate!(type = "png", px_per_unit = 1.5)
set_theme!(fontsize = 13)

const ROOT = normpath(joinpath(@__DIR__, ".."))
const CSV_PATH = joinpath(ROOT, "data", "japan_usgs.csv");
""")

# ---------------------------------------------------------------------------
md(r"""
## 1. Surová data

Katalog se stahuje z API USGS (FDSN) po rocích pro výřez 24–46° s. š. a 122–148° v. d.
s magnitudem **M ≥ 4.5**, tedy se slabší hranicí, než jakou nakonec používají modely
(aby šlo s prahem experimentovat bez nového stahování).
""")

code(r"""
raw = CSV.read(CSV_PATH, DataFrame)
raw.time = EarthquakePredictionJapan.parse_usgs_time.(raw.time)
@printf("%d událostí, %d sloupců, období %s až %s\n", nrow(raw), ncol(raw),
    Date(minimum(raw.time)), Date(maximum(raw.time)))
first(raw[:, [:time, :latitude, :longitude, :depth, :mag, :magType, :place]], 5)
""")

code(r"""
describe(raw[:, [:latitude, :longitude, :depth, :mag]], :mean, :min, :median, :max, :nmissing)
""")

md(r"""
Modely používají jen pět sloupců: čas, polohu, hloubku a magnitudo. Ostatní sloupce
(chyby měření, počet stanic, …) chybí u velké části starších záznamů, takže by
vstup do modelu nebyl konzistentní v čase.
""")

code(r"""
cols = [:nst, :gap, :dmin, :rms, :horizontalError, :depthError, :magError]
DataFrame(sloupec = string.(cols), chybí_procent = [round(100 * mean(ismissing, raw[!, c]); digits = 1) for c in cols])
""")

# ---------------------------------------------------------------------------
md(r"""
## 2. Čištění dat

Stejné kroky jako `clean_catalog` v `src/data/load.jl`. Tabulka ukazuje, kolik
událostí po každém kroku zbude.
""")

code(r"""
bounds = JAPAN
steps = Pair{String,Int}["staženo (M ≥ 4.5)" => nrow(raw)]
d = filter(:type => ==("earthquake"), raw);                                  push!(steps, "jen typ earthquake" => nrow(d))
d = dropmissing(d, [:time, :latitude, :longitude, :depth, :mag]);            push!(steps, "bez chybějících hodnot" => nrow(d))
d = unique(d, :id);                                                          push!(steps, "bez duplicitních id" => nrow(d))
d = filter(r -> (r.latitude, r.longitude) in bounds, d);                     push!(steps, "uvnitř výřezu" => nrow(d))
d = filter(:mag => >(5.0), d);                                               push!(steps, "M > 5.0" => nrow(d))

catalog = load_catalog(CSV_PATH)
@assert nrow(catalog) == last(steps).second   # sedí s funkcí z balíčku
DataFrame(krok = first.(steps), událostí = last.(steps))
""")

md(r"""
Stažená data jsou už čistá (API vrací jen zemětřesení z výřezu, bez chybějících hodnot
a duplicit), kontroly v `clean_catalog` jsou pojistka pro jiné katalogy. Jediný krok,
který data opravdu mění, je **práh M > 5.0**: zbude 3 681 z 19 940 událostí (18 %).
Proč se tolik dat zahazuje, ukazuje oddíl 4.
""")

# ---------------------------------------------------------------------------
md(r"""
## 3. Kde zemětřesení vznikají

Japonsko leží na styku čtyř litosférických desek. Pacifická a Filipínská deska se
podsouvají pod Japonsko (subdukce), proto jsou zemětřesení soustředěná podél
hlubokomořských příkopů východně od ostrovů a směrem na západ se zanořují hlouběji.
""")

code(r"""
df = catalog
big = first(sort(df, :magnitude; rev = true), 8)

fig = Figure(size = (1100, 620))
ax = Axis(fig[1, 1]; title = "Zemětřesení M > 5.0 (1990–2025), barva = hloubka",
    xlabel = "Zeměpisná délka [°]", ylabel = "Zeměpisná šířka [°]", aspect = DataAspect())
order = sortperm(df.depth; rev = true)          # mělké navrch
sc = scatter!(ax, df.longitude[order], df.latitude[order];
    color = df.depth[order], colormap = :viridis, colorscale = log10, colorrange = (5, 700),
    markersize = 1.6 .* (df.magnitude[order] .- 4.5) .^ 2, alpha = 0.7)
scatter!(ax, big.longitude, big.latitude; marker = :star5, markersize = 18,
    color = :red, strokecolor = :black, strokewidth = 0.8)
east = big.longitude .> 145                     # popisky u pravého okraje doleva
text!(ax, big.longitude, big.latitude;
    text = [@sprintf("M%.1f %d", m, year(t)) for (m, t) in zip(big.magnitude, big.time)],
    offset = [(e ? -10 : 10, 0) for e in east], fontsize = 10,
    align = [(e ? :right : :left, :center) for e in east])
limits!(ax, bounds.min_lon, bounds.max_lon, bounds.min_lat, bounds.max_lat)
Colorbar(fig[1, 2], sc; label = "Hloubka [km]", ticks = [10, 30, 100, 300, 700])

# Řez přes severní Honšú: hloubka proti zeměpisné délce.
ax2 = Axis(fig[1, 3]; title = "Řez 36–41° s. š.: hloubka vs. délka",
    xlabel = "Zeměpisná délka [°]", ylabel = "Hloubka [km]", yreversed = true)
sel = (36 .<= df.latitude .<= 41) .& (df.longitude .>= 134)
scatter!(ax2, df.longitude[sel], df.depth[sel]; markersize = 4, color = (:black, 0.4))
colsize!(fig.layout, 3, Relative(0.35))
fig
""")

code(r"""
h = fit(Histogram, df.depth, [0, 20, 40, 70, 100, 200, 300, 700])
DataFrame(hloubka_km = ["$(a)–$(b)" for (a, b) in zip(h.edges[1][1:end-1], h.edges[1][2:end])],
    událostí = h.weights, procent = round.(100 .* h.weights ./ sum(h.weights); digits = 1))
""")

code(r"""
# Pevné hloubky: když se hloubka z dat nedá určit, USGS ji zafixuje na typickou hodnotu.
fixed = [10.0, 33.0, 35.0]
DataFrame(hloubka_km = fixed, událostí = [count(==(d), df.depth) for d in fixed],
    procent = [round(100 * mean(df.depth .== d); digits = 1) for d in fixed])
""")

md(r"""
**Co z toho plyne pro modely:**

* Zemětřesení tvoří úzké pásy podél příkopů (Kurilsko-kamčatský, Japonský, Izu-Bonin
  a Rjúkjú). Poloha tedy nese informaci o tom, **ve které zóně** se událost odehrála,
  a sousední události ze stejné série dotřesů leží blízko sebe. Proto jsou šířka
  a délka mezi příznaky okna.
* Řez vpravo ukazuje **Wadatiho–Benioffovu zónu**: zemětřesení se směrem na západ
  zanořují až do ~600 km spolu s podsouvanou Pacifickou deskou. 85 % událostí je
  mělčích než 70 km, hluboká zemětřesení jsou samostatná populace
  (např. M 7.8 v roce 2015 v hloubce 664 km) s jiným chováním, mimo jiné mají
  málo dotřesů. I proto je hloubka příznakem.
* Asi **28 % hloubek je zafixovaných** na 10, 33 nebo 35 km (vodorovné čáry v řezu).
  Hloubka je tedy zašuměný příznak. Neodstraňuje se, protože by tím zmizela velká
  část mělkých událostí, ale je dobré to vědět při interpretaci.
""")

# ---------------------------------------------------------------------------
md(r"""
## 4. Proč práh M > 5.0

Katalog USGS je globální a malá zemětřesení u Japonska nezachytí vždy stejně spolehlivě.
Dva projevy:

* **počet slabých událostí v čase roste**, i když počet silných je stabilní – to je změna
  v detekci a zpracování, ne v seismicitě,
* **slabé události mají jiný typ magnituda** (`mb`, z objemových vln, které u silných
  zemětřesení saturuje) než silné (momentové magnitudo `Mw*`).
""")

code(r"""
raw.year = year.(raw.time)
yearly = combine(groupby(raw, :year),
    :mag => (m -> count(x -> x <= 5.0, m)) => :slabé,
    :mag => (m -> count(>(5.0), m)) => :silné)
yearly.poměr = round.(yearly.slabé ./ yearly.silné; digits = 2)

fig = Figure(size = (1100, 380))
ax = Axis(fig[1, 1]; title = "Počet událostí za rok", xlabel = "Rok", yscale = log10)
scatterlines!(ax, yearly.year, yearly.slabé; label = "4.5 ≤ M ≤ 5.0")
scatterlines!(ax, yearly.year, yearly.silné; label = "M > 5.0")
axislegend(ax; position = :lt)
ax2 = Axis(fig[1, 2]; title = "Poměr slabých a silných událostí", xlabel = "Rok",
    ylabel = "slabé / silné")
scatterlines!(ax2, yearly.year, yearly.poměr; color = :gray30)
fig
""")

code(r"""
@printf("Poměr slabé/silné: 1990–2009 průměr %.2f, 2012–2025 průměr %.2f\n",
    mean(yearly.poměr[yearly.year .<= 2009]), mean(yearly.poměr[yearly.year .>= 2012]))

raw.mag_bin = round.(raw.mag; digits = 1)
raw.mw = startswith.(lowercase.(string.(raw.magType)), "mw")
mtype = combine(groupby(filter(:mag_bin => <=(7.0), raw), :mag_bin),
    nrow => :událostí, :mw => (x -> round(100 * mean(x); digits = 1)) => :procent_Mw)
first(sort(mtype, :mag_bin), 16)
""")

md(r"""
**Proč tedy M > 5.0:**

* Počet silných událostí (M > 5) je v čase stabilní, kolem 70–110 za rok (kromě roku 2011).
  Počet slabých (4.5–5.0) se ale kolem roku 2010 skokově zvýšil a **poměr slabé/silné
  vzrostl z ~3.2 na ~6.1**. To není změna v přírodě, ale v tom, co katalog zachytí
  a jak magnitudo určí. S událostmi pod 5.0 by vstupní data měnila charakter
  právě mezi trénovací (1990–2012) a testovací (2019–2025) částí.
* Pod M 5.0 je přes 80 % magnitud jiného typu než `Mw` (většinou `mb`), od M 5.1 výš už převažuje momentové
  magnitudo `Mw` (51 % v binu 5.1 a dál roste). `mb` a `Mw` nejsou totéž číslo
  a u silných zemětřesení `mb` saturuje. Práh 5.0 je hranice, nad kterou
  je stupnice převážně jednotná.
* Práh je ostrý (`> 5.0`), protože samotný bin 5.0 je ještě převážně `mb` (jen 33 % `Mw`).
""")

# ---------------------------------------------------------------------------
md(r"""
## 5. Rozdělení magnitud: Gutenbergův–Richterův zákon

$\log_{10} N(\ge M) = a - b\,M$, kde $b \approx 1$. Magnitudo nad prahem má tedy
exponenciální rozdělení. Parametr $b$ se odhaduje metodou maximální věrohodnosti
(Aki–Utsu, s korekcí na zaokrouhlení na 0.1):
$\hat b = \dfrac{\log_{10} e}{\bar M - (M_{\min} - \Delta M / 2)}$.
""")

code(r"""
M = df.magnitude
Mmin, ΔM = 5.1, 0.1
b = log10(ℯ) / (mean(M) - (Mmin - ΔM / 2))
a = log10(length(M)) + b * Mmin

grid = 5.1:0.1:maximum(M)
Ncum = [count(>=(m - 1e-9), M) for m in grid]

fig = Figure(size = (1100, 400))
ax = Axis(fig[1, 1]; title = @sprintf("Gutenbergův–Richterův zákon (b = %.2f)", b),
    xlabel = "Magnitudo M", ylabel = "N(≥ M)", yscale = log10)
scatter!(ax, collect(grid), Ncum; label = "data")
lines!(ax, [5.1, 9.1], 10 .^ (a .- b .* [5.1, 9.1]); color = :red, label = "log₁₀N = a − bM")
axislegend(ax)
ax2 = Axis(fig[1, 2]; title = "Histogram magnitud", xlabel = "Magnitudo M", ylabel = "Událostí")
hist!(ax2, M; bins = 5.05:0.1:9.15, color = (:steelblue, 0.8))
fig
""")

code(r"""
β = b * log(10)
@printf("b = %.2f, β = b·ln10 = %.2f\n", b, β)
@printf("Teoretická MAE predikce mediánem (bez jakékoli informace): ln2/β = %.3f\n", log(2) / β)
@printf("Skutečná MAE mediánu na datech:                             %.3f\n", mean(abs.(M .- median(M))))
""")

md(r"""
Data sedí na přímku Gutenbergova–Richterova zákona v rozsahu přes tři řády
(odchylka nad M 8.3 je jen to, že tam jsou jednotlivé události). Odhad **b = 1.02**
odpovídá typické hodnotě pro subdukční zóny.

**Důsledek pro predikci magnituda:** když má magnitudo exponenciální rozdělení
nezávislé na minulosti, nejlepší možná predikce bez další informace je medián
a ten má MAE **0.295**. Modely v projektu dosahují na testu MAE 0.30–0.32, tedy
jsou na této hranici. To, že nepřekonaly baseline, není chyba modelů, ale vlastnost
dat (oddíl 8 to ověřuje přímo).
""")

# ---------------------------------------------------------------------------
md(r"""
## 6. Výskyt v čase

Seismicita není rovnoměrná. Jasně dominuje rok 2011 (zemětřesení Tóhoku, M 9.1,
11. 3. 2011) s tisíci dotřesy.
""")

code(r"""
monthly = combine(groupby(transform(df, :time => ByRow(t -> Date(year(t), month(t))) => :měsíc), :měsíc), nrow => :n)
fig = Figure(size = (1100, 330))
ax = Axis(fig[1, 1]; title = "Počet událostí M > 5.0 za měsíc", ylabel = "Událostí", yscale = log10,
    xticks = (Dates.value.(Date.(1990:5:2025)), string.(1990:5:2025)))
barplot!(ax, Dates.value.(monthly.měsíc), monthly.n; gap = 0, color = :steelblue)
fig
""")

code(r"""
n2011 = count(t -> year(t) == 2011, df.time)
nmar = count(t -> Date(2011, 3, 11) <= Date(t) <= Date(2011, 3, 31), df.time)
@printf("Rok 2011: %d událostí (%.1f %% celého katalogu), z toho 11.–31. 3. 2011: %d\n",
    n2011, 100 * n2011 / nrow(df), nmar)
per_year = values(countmap(year.(df.time)))
@printf("Medián za rok: %.0f událostí, rok 2011 je %.1f× nad mediánem\n", median(per_year), n2011 / median(per_year))
""")

md(r"""
Kromě roku 2011 jsou v grafu vidět i menší série, např. Hokkaidó-Tóhó-oki 1994 (M 8.3)
nebo Izu 2000 (roj zemětřesení). **Jediný rok 2011 tvoří 18 % celého katalogu**
a 26 % trénovacích dat, což se projeví v oddíle 9.
""")

# ---------------------------------------------------------------------------
md(r"""
## 7. Doba mezi událostmi: zemětřesení se shlukují

Kdyby zemětřesení vznikala nezávisle (Poissonův proces), doba mezi nimi by měla
exponenciální rozdělení a variační koeficient $\mathrm{CV} = \sigma / \mu = 1$.
Shlukování (dotřesy) dává víc velmi krátkých i velmi dlouhých intervalů a $\mathrm{CV} > 1$.
""")

code(r"""
dt_days = Dates.value.(diff(df.time)) ./ 86_400_000
μdt = mean(dt_days)
@printf("Průměr %.2f dne, medián %.2f dne, CV = %.2f\n", μdt, median(dt_days), std(dt_days) / μdt)
@printf("Do 1 hodiny od předchozí události: %.1f %% (Poisson by dal %.1f %%)\n",
    100 * mean(dt_days .< 1 / 24), 100 * (1 - exp(-1 / 24 / μdt)))

# Histogram v logaritmické škále času proti Poissonovu procesu se stejnou intenzitou.
edges = 10 .^ range(-4, 2.5; length = 40)
h = fit(Histogram, dt_days, edges)
poisson = length(dt_days) .* (exp.(-edges[1:end-1] ./ μdt) .- exp.(-edges[2:end] ./ μdt))
centers = sqrt.(edges[1:end-1] .* edges[2:end])

fig = Figure(size = (1100, 380))
ax = Axis(fig[1, 1]; title = "Doba mezi událostmi", xlabel = "Dny od předchozí události",
    ylabel = "Počet", xscale = log10)
barplot!(ax, centers, h.weights; width = diff(edges), gap = 0, color = (:steelblue, 0.7), label = "data")
lines!(ax, centers, poisson; color = :red, linewidth = 2, label = "Poissonův proces")
vlines!(ax, [1 / 24, 1, 30]; color = :gray60, linestyle = :dash)
text!(ax, [1 / 24, 1, 30], [0, 0, 0]; text = [" 1 h", " 1 den", " 1 měsíc"], align = (:left, :bottom), fontsize = 10)
axislegend(ax; position = :lt)
fig
""")

md(r"""
Rozdíl proti Poissonovu procesu je obrovský: **20 % událostí přijde do hodiny
po předchozí**, nezávislý proces by dal 1.2 %. Rozdělení je rozprostřené přes šest
řádů (od sekund po měsíce), proto se cíl `TimeToNext` bere v logaritmu,
`log(1 + dny)`. V lineární škále by pár dlouhých pauz převážilo všechny krátké.
""")

md(r"""
### Omoriho zákon: dotřesy po Tóhoku

Četnost dotřesů klesá s časem $t$ od hlavního otřesu přibližně jako
$n(t) = K / (t + c)^p$ s $p \approx 1$. V log–log grafu je to přímka se sklonem $-p$.
""")

code(r"""
t0 = DateTime(2011, 3, 11, 5, 46, 24)
after = filter(:time => t -> t0 < t <= t0 + Day(1000), df)
t_days = Dates.value.(after.time .- t0) ./ 86_400_000
bins = 10 .^ range(-2, 3; length = 21)
counts = fit(Histogram, t_days, bins).weights
rate = counts ./ diff(bins)                       # událostí za den
mid = sqrt.(bins[1:end-1] .* bins[2:end])
ok = (counts .> 0) .& (mid .> 0.1)                # prvních ~2 h katalog nestíhá
p_fit = -cov(log10.(mid[ok]), log10.(rate[ok])) / var(log10.(mid[ok]))
background = count(t -> year(t) in 2000:2009, df.time) / (10 * 365.25)

fig = Figure(size = (700, 420))
ax = Axis(fig[1, 1]; title = @sprintf("Dotřesy po Tóhoku 2011 (sklon p ≈ %.2f)", p_fit),
    xlabel = "Dny od hlavního otřesu", ylabel = "Událostí M > 5.0 za den", xscale = log10, yscale = log10)
scatter!(ax, mid[counts .> 0], rate[counts .> 0]; color = :steelblue)
hlines!(ax, [background]; color = :gray50, linestyle = :dash, label = "průměr 2000–2009")
axislegend(ax; position = :rt)
fig
""")

code(r"""
# Kdy se četnost vrátila na úroveň před rokem 2011?
back = findfirst(i -> mid[i] > 1 && rate[i] <= 2 * background, eachindex(mid))
@printf("Pozaďová četnost 2000–2009: %.2f události za den\n", background)
back === nothing || @printf("Na dvojnásobek pozadí klesla četnost asi po %.0f dnech\n", mid[back])
""")

md(r"""
Po prvních několika hodinách (kdy katalog nestíhá zaznamenat všechny překrývající se
události, proto plochý začátek) klesá četnost s **p ≈ 0.94**, v souladu s Omoriho
zákonem (p ≈ 1). Zvýšená aktivita trvá měsíce. To je přesně ta paměť procesu,
kterou může model využít: **z posledních událostí jde poznat, jestli právě běží
série dotřesů, a tedy jestli další událost přijde brzy**.
""")

# ---------------------------------------------------------------------------
md(r"""
## 8. Závisí příští událost na předchozích?

Tohle je klíčová otázka pro volbu cíle. Autokorelace posloupnosti magnitud
a posloupnosti $\log(1 + \Delta t)$ pro posuny 1–20 událostí.
""")

code(r"""
logdt = log1p.(dt_days)
mags = df.magnitude
lags = 1:20
ac_mag = autocor(mags, lags)
ac_dt = autocor(logdt, lags)
band = 1.96 / sqrt(length(mags))      # 95% pás pro nezávislou posloupnost

fig = Figure(size = (1100, 380))
ax = Axis(fig[1, 1]; title = "Autokorelace", xlabel = "Posun (počet událostí)", ylabel = "Korelace")
barplot!(ax, collect(lags) .- 0.2, ac_mag; width = 0.4, color = :steelblue, label = "magnitudo")
barplot!(ax, collect(lags) .+ 0.2, ac_dt; width = 0.4, color = :darkorange, label = "log(1 + Δt)")
hspan!(ax, -band, band; color = (:gray, 0.2))
axislegend(ax)

# Podmíněné průměry: co následuje po krátké / dlouhé pauze a po silném zemětřesení.
ax2 = Axis(fig[1, 2]; title = "Příští událost po krátké a dlouhé pauze",
    xlabel = "log(1 + Δt) předchozí události", ylabel = "log(1 + Δt) příští události")
q = quantile(logdt, 0:0.1:1)
grp = [searchsortedlast(q, x; lt = <=) for x in logdt[1:end-1]]
grp = clamp.(grp, 1, 10)
x = [mean(logdt[1:end-1][grp .== g]) for g in 1:10]
y = [mean(logdt[2:end][grp .== g]) for g in 1:10]
scatterlines!(ax2, x, y; color = :darkorange, label = "průměr v decilu")
hlines!(ax2, [mean(logdt)]; color = :gray50, linestyle = :dash, label = "celkový průměr")
axislegend(ax2; position = :lt)
fig
""")

code(r"""
prev_big = mags[1:end-1] .>= 7
@printf("Magnitudo po události M ≥ 7: průměr %.2f (n = %d), jinak %.2f\n",
    mean(mags[2:end][prev_big]), count(prev_big), mean(mags[2:end][.!prev_big]))
# logdt[j] je doba mezi událostí j a j + 1, tedy čas do další události po události j.
@printf("log(1+Δt) po události M ≥ 7: průměr %.2f (≈ %.1f h), jinak %.2f (≈ %.1f dne)\n",
    mean(logdt[prev_big]), 24 * (exp(mean(logdt[prev_big])) - 1),
    mean(logdt[.!prev_big]), exp(mean(logdt[.!prev_big])) - 1)
@printf("Autokorelace s posunem 1: magnitudo %.3f, log(1+Δt) %.3f (95%% pás nezávislosti ±%.3f)\n",
    ac_mag[1], ac_dt[1], band)
""")

md(r"""
Tohle je hlavní argument pro volbu cíle:

| | magnitudo | čas do další události |
|---|---|---|
| autokorelace s posunem 1 | 0.075 | **0.45** |
| po události M ≥ 7 | průměr 5.58 místo 5.48 (+0.1) | ~13 h místo ~1.9 dne |
| podmíněný průměr (graf vpravo) | – | od 0.2 po krátké pauze do 1.5 po dlouhé |

* **Magnitudo** má korelaci s minulostí jen těsně nad pásem nezávislosti (šedý pás).
  Rozdíl +0.1 po silném zemětřesení je menší než čtvrtina směrodatné odchylky
  (0.43). Prakticky se předpovědět nedá.
* **Čas do další události** silně závisí na předchozích intervalech: po krátké pauze
  přijde zase krátká (série dotřesů), po dlouhé zase dlouhá. Tuhle závislost se modely
  můžou naučit, a proto na tomto cíli baseline překonávají.

**Proč okno k = 10:** autokorelace času s rostoucím posunem klesá, nejvíc informace
nesou poslední události. Okno o 10 událostech zachytí začátek i průběh typické série,
a přitom zůstává dost trénovacích oken a malý počet vstupů (5 × 10 = 50 příznaků
pro MLP, Random Forest a GP). Pomalý pokles autokorelace za posunem 10 je dán hlavně
dlouhodobými změnami intenzity (rok 2011 proti klidným rokům), ne krátkodobou pamětí.
""")

# ---------------------------------------------------------------------------
md(r"""
## 9. Chronologické dělení na train / val / test

Okna se tvoří nad celým katalogem a pak se dělí podle času 70 / 15 / 15 %.
Náhodné dělení by bylo chybou: sousední okna se z 9/10 překrývají a události
ze stejné série dotřesů by se dostaly do trénovacích i testovacích dat.
""")

code(r"""
splits = Dict(name => chronological_split(make_windows(df; k = 10, target))
    for (name, target) in ("magnitudo" => Magnitude(), "čas do další" => TimeToNext()))
s = splits["magnitudo"]
DataFrame(část = ["train", "val", "test"],
    od = [Date(first(p.time)) for p in (s.train, s.val, s.test)],
    do_ = [Date(last(p.time)) for p in (s.train, s.val, s.test)],
    oken = [length(p) for p in (s.train, s.val, s.test)],
    událostí_za_rok = [round(length(p) / (Dates.value(last(p.time) - first(p.time)) / 86_400_000 / 365.25); digits = 0)
        for p in (s.train, s.val, s.test)],
    z_toho_2011 = [count(t -> year(t) == 2011, p.time) for p in (s.train, s.val, s.test)])
""")

code(r"""
fig = Figure(size = (1100, 380))
for (i, name) in enumerate(["magnitudo", "čas do další"])
    s = splits[name]
    ax = Axis(fig[1, i]; title = "Cíl: $name", ylabel = "Hustota",
        xlabel = name == "magnitudo" ? "Magnitudo" : "log(1 + dny do další události)")
    for (part, color) in ((s.train, :steelblue), (s.val, :darkorange), (s.test, :seagreen))
        density!(ax, part.y; color = (color, 0.25), strokecolor = color, strokewidth = 2)
    end
    Legend(fig[2, i], [PolyElement(color = (c, 0.5)) for c in (:steelblue, :darkorange, :seagreen)],
        ["train", "val", "test"]; orientation = :horizontal, framevisible = false)
end
fig
""")

code(r"""
DataFrame(cíl = repeat(["magnitudo", "čas do další"]; inner = 3), část = repeat(["train", "val", "test"], 2),
    průměr = [round(mean(p.y); digits = 3) for n in ["magnitudo", "čas do další"] for p in (splits[n].train, splits[n].val, splits[n].test)],
    směr_odchylka = [round(std(p.y); digits = 3) for n in ["magnitudo", "čas do další"] for p in (splits[n].train, splits[n].val, splits[n].test)])
""")

# ---------------------------------------------------------------------------
md(r"""
* **Magnitudo** má ve všech třech částech stejné rozdělení. Úloha je stacionární,
  jen bez signálu.
* **Čas do další události** se mezi částmi liší: v trénovací části je mnohem víc
  hodnot u nuly, protože obsahuje celou sérii po Tóhoku (659 událostí z roku 2011).
  Průměr cíle je v trénovací části 0.96, ve validační 1.31 a v testovací 1.21.

To vysvětluje, proč je u neuronových sítí trénovací loss výrazně nižší než validační:
nejde jen o přeučení, validační a testovací období jsou klidnější než trénovací.
Chronologické dělení to nezakrývá, a to je správně, protože v reálném nasazení by
model také predikoval budoucnost, která nemusí vypadat jako minulost.
""")

md(r"""
## 10. Shrnutí: proč je projekt postavený takhle

| Rozhodnutí | Důvod (oddíl) |
|---|---|
| Výřez 24–46° s. š., 122–148° v. d. | pokrývá celý japonský oblouk a všechny čtyři subdukční zóny (3) |
| Příznaky: čas od předchozí, poloha, hloubka, magnitudo | jen sloupce úplné pro celé období. Ostatní chybí u 25–68 % záznamů (1) |
| Poloha a hloubka jako příznaky | události tvoří oddělené zóny, mělká a hluboká zemětřesení se chovají jinak (3) |
| Práh M > 5.0 | nad ním je katalog v čase stabilní a převažuje momentové magnitudo `Mw` (4) |
| Magnitudo se predikovat nedá | Gutenbergův–Richterův zákon, b = 1.02, autokorelace ~0.05, MAE mediánu 0.295 je hranice (5, 8) |
| Druhý cíl: čas do další události | shlukování (CV = 1.40, 20 % do hodiny), Omoriho zákon p ≈ 0.94, autokorelace 0.45 (7, 8) |
| `log(1 + dny)` | interval se pohybuje přes šest řádů, logaritmus je srovná (7) |
| Okno k = 10 | nejvíc informace nesou poslední události, okno zachytí průběh série a vstup zůstane malý (8) |
| Chronologické dělení 70/15/15 | překrývající se okna a série dotřesů by při náhodném dělení prosákly do testu (9) |
| Pravděpodobnostní výstup | i nejlepší model nechává velkou nejistotu, interval je užitečnější než jedno číslo (5, 7) |
""")


# ---------------------------------------------------------------------------
def build(path):
    nb = {
        "cells": [],
        "metadata": {
            "kernelspec": {"display_name": "Julia 1.13", "language": "julia", "name": "julia-1.13"},
            "language_info": {"name": "julia", "file_extension": ".jl", "mimetype": "application/julia"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    for i, (kind, text) in enumerate(CELLS):
        cell = {"cell_type": kind, "id": f"cell-{i:02d}", "metadata": {}, "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        nb["cells"].append(cell)
    Path(path).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    build(Path(__file__).with_name("data_analysis.ipynb"))
