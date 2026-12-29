# Model story tabs

The left panel has four tabs (`Machine Learning`, `Frontend`, `Backend`, `Deployment`) explaining how the app is built. Under `Machine Learning`, section `4. How Good Is It` shows the served model's measured quality from `/api/v1/metadata` `quality`.

## Sub-features

- `story-tabs` each tab shows its own heading.
- `story-quality` `4. How Good Is It` shows the typical error (`median_abs_pct_error`, one decimal), average miss and within-20% share from the API, or a sentence saying the API sends none.

## How to get to it (user POV)

- Open the site; the story panel is on the left (on top on a phone). Click a tab.

## Driving it with control.sh

Preconditions:

- Baseline from the README; doctor shows `quality=yes`.

- **Tabs.** Click `Frontend`, `Backend`, `Deployment`, `Machine Learning`. Run `control.sh drive story`. Headings `Frontend Architecture`, `Backend Architecture`, `Deployment Pipeline`, `Machine Learning Pipeline` show in turn.
- **Quality.** The `4. How Good Is It` section text includes the API's `median_abs_pct_error` to one decimal plus `%` (24.7% today) and `share_within_20_pct` as a whole percent (42%).
- **Proof.** `story-quality.png` (+ `.aria.txt`), and the `/metadata` response in `network.json`.

## Gotchas

- `quality` is null when `metrics.json` was measured on other weights than the served ones; then the section says `The API isn't sending measured figures...` and the journey fails on purpose. Retrain with `python -m ml.train` so the artifacts agree, don't weaken the check.
- Each tab renders a button inside the `tab` button; target `getByRole('tab', { name })`, not the inner button.
