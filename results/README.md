# Source data of the figures

This folder holds the values behind every data figure of the article *Coupling fleet electrification and depot
energy systems: Multi-period optimization for battery electric trucks in Germany and the United Kingdom*. Each
table contains exactly the values that the figure draws, in the units of its axis labels. Money values are real
EUR of 2025, discounted to 2025 unless the axis label states otherwise.

| File | Figure | Content |
|---|---|---|
| `fig2.csv` | Fig. 2 | Main price paths of the model per stage |
| `fig3.csv` | Fig. 3 | Battery electric trucks, charging points by power, photovoltaics, and storage per stage, with the scenario band |
| `fig4.csv` | Fig. 4 | Annual mileage per truck in the final stage, and CO2 per truck and year by source |
| `fig5.csv` | Fig. 5 | Sorted annual load duration curves of the hourly grid import per stage |
| `fig6.csv` | Fig. 6 | Difference against the all-diesel fleet per truck by cost item, and the cumulative difference per stage |
| `fig7.csv` | Fig. 7 | One-at-a-time scenarios that reverse the sign of the difference |
| `fig8.csv` | Fig. 8 | National scale-up: cost difference, avoided CO2, electricity, and added depot capacity |
| `figB1.csv` | Fig. B.1 | Duty cycles: daily distance, daily energy, and share of trucks at the depot |
| `figB2.csv` | Fig. B.2 | Peak grid import at hourly and 15 min resolution |
| `figB3.csv` | Fig. B.3 | Vehicle switch against depot optimization |
| `figB4.csv` | Fig. B.4 | Shift of the switching stage per truck and share of the scope that runs electric |
| `figB5.csv` | Fig. B.5 | All one-at-a-time scenarios |

Fig. 1 is a schematic without data. Each `figX_run_ids.txt` names the model runs behind the figure.

The results of the British depot (Depot C) and of the scale-up to the United Kingdom are in separate files with the
suffix `_depot_c`, for example `fig3_depot_c.csv`. They follow the same columns.

## Columns

| Column | Meaning |
|---|---|
| `figure`, `panel` | Figure and panel letter as in the article |
| `panel_title`, `x_label`, `y_label` | Heading and axis labels of the panel, which carry the units |
| `depot` | Depot A, B, or C where the value belongs to one depot, empty for values shared by both countries or national values for Germany |
| `series` | Legend entry of the series, empty where the panel title or the category names the series |
| `kind` | `line`, `marker`, `bar` (vertical), `barh` (horizontal), `band` (shaded range), `segment`, `hline`, `vline` (reference lines), or `text` (value label printed in the figure) |
| `category` | Category label of a categorical axis, for example the cost item or the scenario |
| `x`, `y` | Position of the point, the centre of a vertical bar, or the bar's category position |
| `x2`, `y2` | End of a horizontal bar (`x2`), top of a vertical bar or upper edge of a band (`y2`), end of a segment |
| `value` | Length of a bar, that is, `x2 - x` or `y2 - y`. Stacked and waterfall bars give the contribution of each item |
| `text` | Printed value label or note |
| `color`, `linestyle` | Colour and line style of the mark. Blue marks Germany, orange marks the United Kingdom |

## National scale-up

`scaling_inputs/` holds the aggregated depot results and the national statistics that the scale-up of Section 3.13
and Appendix E uses: cost, emission, and energy results per depot, scenario, and stage, and the vehicle-kilometer
and fleet statistics of both countries. With these tables the scale-up runs without the run outputs,

    tandem scale --inputs results/scaling_inputs --out scaling_out

and reproduces the national results of Fig. 8 and Section 4.7. Money values are real EUR of 2025, CO2 in tonnes,
energy in kWh, and capacities in kW, kWp, and kWh. A positive cost difference means a higher cost of the battery
electric pathway.
The files with the suffix `_depot_c` add Depot C and thereby the scale-up to the United Kingdom.

## Rounding and anonymity

The operators of the case-study depots appear only as Depot A, B, and C. The annual mileage per truck in Fig. 4a and
Fig. B.4 is rounded to 1,000 km, and the trucks carry no vehicle number, only their position in the figure. The
shift of the switching stage in Fig. B.4 is given in whole stages of five years, without the small offset that keeps
overlapping points visible in the figure. Fig. 5 gives sorted load duration curves, which carry no time of day. The
photovoltaic capacity of Depot B is rounded to whole kWp.

The tables are generated from the run outputs of the article with an internal export script. The run outputs themselves
contain operator data and are not part of the repository.
