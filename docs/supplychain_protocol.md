# Autonomous Supply Chain Optimization — evaluation protocol

The original Favorita project remains intact. Its published reports are prior repository artifacts, not re-executed by this extension.

## Data

UCI Online Retail (Chen, D., 2015), [dataset 352](https://archive.ics.uci.edu/dataset/352/online+retail), CC BY 4.0. Download the original archive, record SHA-256 and validate its row count. Keep positive purchases with positive prices and physical product-like stock codes, excluding cancellation invoices. Aggregate daily quantities in three preselected markets (UK, France, Germany) for six SKUs selected by volume before 2011-08-01 only. Fill absent daily observations with zero recorded purchases; exclude the incomplete final day. This is recorded purchasing activity, not unconstrained demand. The warehouses, costs, lead times and supply limits are hypothetical. No customer identifiers are needed or published.

## Chronological forecasts

Fit direct seven-day HistGradientBoosting Poisson regression on targets through July 2011. Compare moving average and seasonal naive. Model features use only the origin's observed history and future calendar, never future sales. Select by node-scaled MAE on August windows. Use September residual blocks from the frozen model to represent joint multi-market and multi-horizon uncertainty. Evaluate October–December origins with fully observed seven-day target windows; the rolling inventory backtest uses the first day of each origin. Empirical P10/P50/P90 and pinball losses are reported. Overlapping forecast windows and possible seasonal distribution shift mean the intervals have no formal conformal coverage guarantee. The holdout is not used to select the model.

## Replenishment

Continuous nonnegative order decisions for each market/SKU and day are shared across scenarios. Scenario-specific end-of-day inventory and lost sales satisfy flow conservation and lost sales cannot exceed demand. The supplier has a shared daily capacity estimated from the training demand 75th percentile. The objective minimizes purchase costs plus mean scenario holding and lost-sales costs. Orders arrive next morning. A rolling controller commits only the first order and updates inventory from realized purchases. No backorders, stock transfers, integer packages or terminal salvage value are modeled. The deterministic LP uses the selected point forecast; the scenario LP samples up to eight full residual blocks without replacement with a fixed date-dependent seed. Compare to a four-week moving-average two-day order-up-to policy with proportional capacity rationing.

Run three policies, two capacity cases (normal and an announced 55% reduction on days 21–30) and three lost-sale penalties (1.5, 3 and 6) on identical purchase sequences and initial stock: 18 backtests. Report hypothetical total cost, fill rate, lost units, inventory and ordering. The disruption is known in advance to all controllers; it is not an unannounced shock. Results depend on modeling choices and a single historical period. No real-world cost savings or service guarantee is implied.

## Reproduction

See the README and GitHub Actions workflow. CI publishes artifacts only when produced; the dashboard never substitutes fabricated data. The prototype does not implement reinforcement learning or claim operational autonomy.
