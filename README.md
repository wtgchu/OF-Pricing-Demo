# Ocean Freight Analytics

A Streamlit project for analyzing freight contribution, forecasting bookings, and evaluating capacity allocation in intra-Asia container shipping. **None of the data shown are real, these are synthetic data for the purpose of demonstrating this project.**

## Why intra-Asia?

This demo focuses on intra-Asia trade lanes because spot rates and short-term quotations(often valid for around one month), are common in these markets. Shorter pricing cycles allow carriers to review rates as booking demand, available capacity, and market conditions change. The project uses this setting to examine short-term dynamic pricing decisions.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

On Streamlit Community Cloud, deploy `app.py` with the entire `data/` and `assets/` folders. No API key is needed.

Check this [link](https://ocean-freight-pricing-demo-mgfbjs9xm3xerombvvecgg.streamlit.app/) for quick demo.

## Using the demo

1. **Freight Pricing:** Select POL, POD, equipment, service and current OF. Review MC and the historical OF benchmark.
2. **Booking Forecasting:** Choose a voyage and days to ETD to inspect projected final bookings and utilization.
3. **Suggested OF:** In Freight Pricing, click **Evaluate recommended OF**. Compare the modeled rate, future bookings, and contribution with the current OF. Use **Simulation assumptions** to test alternative elasticity values.

**Capacity Optimization** contains allocation scenarios. **Demo Data** lets visitors inspect and download sample CSVs. The public app does not accept company-data uploads.

## Model in brief

**Marginal Contribution (MC) per container** is calculated as:

$$
MC = Ocean Freight (OF) + Surcharges - \\text{Variable Cost (VC)} - \\text{Equipment Flow Index (EQI)}
$$

**Booking forecasting** uses historical booking snapshots to estimate remaining net pickup, with seasonality and time-ordered backtesting.

**Price–volume scenarios** use a constant-elasticity demand–price function:

$$
D(p)=D(p\_{\\mathrm{ref}})\\left(\\frac{p}{p\_{\\mathrm{ref}}}\\right)^{\\varepsilon}
$$

The demo elasticity is estimated with Poisson regression on *synthetically generated* price–volume observations, not carrier records. Candidate rates are compared using simulated future demand and simplified multi-leg capacity allocation; existing bookings remain fixed.

**Suggested OF is an indicative scenario reference, not a validated commercial rate.** This feature is still being tested. Its results depend on synthetic demand, assumed price response, and simplified capacity constraints. Do not use it for live quoting without company-specific calibration and validation.

## Using your own company data

Do not upload customer records, rates or booking files to the public demo. The public app has no upload interface. To use private files, create a private copy of the repository and replace the matching CSVs in `data/`, keeping the file names, columns and units expected by the app. This is a manual data integration process, not an automatic import of arbitrary carrier spreadsheets.

The five core CSV schemas checked by `engine.py` are:

|File|Required columns|
|-|-|
|`rates.csv`|`POL, POD, CNTR, VC, EQI, TARGET\\\_MARGIN`|
|`shipments.csv`|`DATE, SVC, VOYAGE, POL, POD, CUSTOMER, CNTR, TEU, OF, MC3` (legacy column name for MC)|
|`bookings.csv`|`SNAPSHOT\\\_DATE, SVC, VOYAGE, DAYS\\\_TO\\\_ETD, BOOKED\\\_TEU, FINAL\\\_TEU, BSA`|
|`capacity.csv`|`SVC, VOYAGE, POD, DEMAND\\\_TEU, MC\\\_PER\\\_TEU, BSA\\\_TEU`|
|`eqi.csv`|`PERIOD, POL, POD, CNTR, EQI`|

Additional supporting files such as `service\\\_costs.csv`, `thc\\\_tariff.csv`, `eqi\\\_master.csv`, `service\\\_routes.csv`, and `rotations.csv` must also match the routes and cost conventions used by the app. Inspect the packaged files as templates before replacing them. All identifiers and equipment types must match across files. Keep container counts, TEU and weight units distinct. Confirm the rate structure, currency, dates, and THC inclusions before using the results.

**Important: replacing CSVs does not estimate your company's price elasticity.** The current function `\\\_cached\\\_dpf()` in `app.py` still calls `generate\\\_panel()` in `demand\\\_price.py`, which creates synthetic price–volume data. To test an independently estimated elasticity, expand **Simulation assumptions** in Freight Pricing and change **Price elasticity (scenario)**. This changes the scenario calculation only; it does not train a model on your records.

For an empirical estimate from your own data, construct a weekly panel (ideally customer × POL × POD × equipment × week) with the applicable OF, booked or lifted containers, service, ETD, capacity and seasonal controls. Include valid zero-volume weeks where a rate was actually available. Estimate, for example, a PPML model:

$$
E\[Q\_{it}\\mid X\_{it}] = \\exp!\\left(\\alpha\_i+\\beta\\log(OF\_{it})+\\gamma X\_{it}+\\delta\_t\\right)
$$

Here $\\beta$ is the **conditional price–volume association** under the log-link specification. Historical agreed OF and lifting alone do not identify causal price elasticity: capacity censoring, changing customer mix and endogenous rate changes can bias the coefficient. Review identification, confidence intervals and out-of-time validation before using any estimate in a commercial decision. If those checks are not available, use a range of plausible elasticities as scenarios rather than presenting one as a measured market response.

To extend the project beyond a scenario override, replace the synthetic `generate\\\_panel()` training path with a separately reviewed estimator for your panel, and update the validation tests. The current app does **not** do that automatically. The scenario optimizer also uses simplified remaining leg capacity, not a verified real-time BSA/BWA ledger.

## Interpretation and limitations

|Metric|Interpretation|
|-|-|
|Current OF|Entered freight rate per container|
|MC / CNTR|Contribution at the entered rate|
|Historical OF|Historical benchmark for the selected port pair and equipment|
|Suggested OF|Indicative candidate rate from a synthetic scenario; still under testing|
|Expected future volume|Future modeled bookings at the candidate rate, not necessarily additional bookings due to repricing|
|Contribution difference|Simulated future contribution at suggested OF minus current OF|

Monte Carlo intervals describe simulation uncertainty under the assumed demand process, not uncertainty about actual customer behavior. The allocation model simplifies real-world leg occupancy, weight, contract commitments, competitor pricing and negotiation. No realized commercial uplift is claimed.

## Research background

* [Schönberger (2020), *Model-based Long-term Pricing in Maritime Container Shipping*](https://doi.org/10.1007/s00550-020-00496-z) — demand–price functions and capacity-constrained pricing. This project is a simpler voyage-level extension, not a reproduction.
* [Gallego \& van Ryzin (1994), *Optimal Dynamic Pricing of Inventories with Stochastic Demand*](https://doi.org/10.1287/mnsc.40.8.999) — conceptual background for pricing limited capacity under uncertain demand.
* [Talluri \& van Ryzin (2004), *Revenue Management Under a General Discrete Choice Model*](https://doi.org/10.1287/mnsc.1030.0147) — choice-based revenue management background, not the current pricing engine.
* [Zurheide \& Fischer, *Revenue Management Methods for the Liner Shipping Industry*](https://tore.tuhh.de/entities/publication/0cebf281-15c7-40ce-bcae-d1e198aa694f) — booking control and capacity opportunity cost.

## Validation

```bash
python -m pytest -q test\\\_dpf\\\_pricing.py test\\\_pricing\\\_summary\\\_cards.py test\\\_pricing\\\_model.py test\\\_seasonal\\\_forecast.py
```

The included tests exercise model logic with synthetic data. They do not validate a real carrier's price response. Development was AI-assisted; assumptions and limitations are provided for review.

