# Predicting Road Roughness With Honest Ranges

I predict how rough a highway will be at its next measurement, give a range around each prediction, and check whether the range is right as often as it claims. I also look at whether roads in freezing climates get rough faster.

## Documents

- [Project Documentation (PDF)](docs/Road_Roughness_Ranges_Documentation.pdf)

## Why

Road agencies plan repairs years ahead. A single predicted number can look more certain than it is. A range that is honest about how sure the model is makes the number safer to use, and it points to the roads that need a closer look.

## Data

Road roughness (IRI, in m/km) from the FHWA Long-Term Pavement Performance (LTPP) program, using a cleaned copy shared on GitHub under the MIT license ([Davino3/IRI-LTPP-ML](https://github.com/Davino3/IRI-LTPP-ML)): 15,940 measurements on 1,550 road sections, 1989 to 2025. I paired each measurement with the next one on the same pavement, 1 to 5 years later, which gave 11,529 pairs from 1,524 sections.

Condition cut-offs: good below 1.5 m/km, fair 1.5 to 2.7, poor above 2.7.

## What I found

**Prediction.** Boosted trees had an average error of 0.086 m/km, against 0.091 for a straight-line model and 0.099 for assuming no change (about 13% less error than no change).

**Ranges.** One range width for every road held the real value 90% of the time overall, as promised. But it held only 77% of the time for fair roads and about 50% for roads that were already poor. Setting the width by the road's current condition fixed this:

| Road today | One width: held | By condition: held | By condition: width (m/km) |
|---|---|---|---|
| Good | 95% | 90% | 0.29 |
| Fair | 77% | 90% | 0.65 |
| Poor | 50% | 93% | 1.49 |

**Climate.** Roads in freezing climates got rougher a little faster (0.056 vs 0.048 m/km per year on average), but the difference was small and its 95% interval included zero. After accounting for age, traffic and current roughness, the freezing effect was close to zero.

![Ranges by condition](figures/fig2_coverage.png)

## Limits

- No rainfall or flood data yet. The climate part only uses temperature and freezing.
- LTPP sections are major highways, not city streets.
- Only 313 pairs start from poor condition.

## How to run it

~~~
pip install numpy pandas scikit-learn matplotlib
git clone https://github.com/Davino3/IRI-LTPP-ML
python src/data.py IRI-LTPP-ML/data/pavement_clean.csv data/pairs.csv
python src/run.py data/pairs.csv results
python src/climate.py data/pairs.csv results/climate_summary.json
python src/figures.py results figures data/pairs.csv
~~~

## Files

| File | What it does |
|---|---|
| `src/data.py` | Builds pairs of back-to-back measurements for each road section |
| `src/run.py` | Trains the three models, tests on held-out sections, and builds the ranges |
| `src/climate.py` | Compares roughness growth in freezing and mild climates |
| `src/figures.py` | Makes the figures |

## Next steps

- Add yearly rainfall from the LTPP climate data and test whether wet roads get rough faster.
- Add flood events and drainage information.
- Try the ranges on a city's own pavement data.

## Author

Aakash Tiwari, M.S. Cybersecurity, Rowan University
