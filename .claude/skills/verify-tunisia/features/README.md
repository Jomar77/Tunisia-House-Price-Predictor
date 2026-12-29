# Tunisia House Price Predictor verification map

This directory is the maintained source for verifying what a user can do on the Tunisia House Price Predictor. Read this index, then use the matching feature file as the recipe.

## Baseline preconditions

- `control.sh up` started the API at `http://127.0.0.1:5400` and the frontend at `http://127.0.0.1:5401` from this checkout.
- `control.sh doctor` prints only `OK` lines, `40 locations`, `currency EUR` and `quality=yes` for the committed artifacts.
- No other state: the API is stateless and reads `artifacts/` at startup. A fresh page load is a clean baseline.
- Never drive an instance this run did not start (`up` refuses busy ports).

## Driving conventions

- Run journeys with `control.sh drive <journey>`; each one starts from a fresh page.
- Use labels and roles (`getByLabel(..., { exact: true })`, `getByRole`), never CSS positions. Choose locations by visible label.
- Compare prices with each other or with the API's own answer, never with hard-coded numbers: a retrain moves them.
- Numbers typed into the form must sit inside `/api/v1/metadata` `input_ranges` (area 51-1120, rooms 1-12, bathrooms 1-6, age 0-40 for the committed model) unless the journey is about refusing them.

## Proof and skip reporting

- Proof is the click, the request it sent, the API answer and the card the user sees: `network.json`, `result.json`, `<step>.png` and `<step>.aria.txt` in the run's evidence folder.
- A failed journey keeps `failure.png`; report which assertion failed and its values from `result.json`.
- Do not report a feature verified through `curl` when its journey is the browser.
- Live-site behaviour is only covered by `control.sh live`, which is read-only.

## Feature entry contract

Each feature file starts with an H1 title and one paragraph describing the user-visible behaviour, then exactly four H2 sections: `Sub-features`, `How to get to it (user POV)`, `Driving it with control.sh`, `Gotchas`.

## Features

- [Predict a price](./predict-price.md) (`predict`): fill the form, get the estimate, 90% range and input summary, at 1280px and 390px.
- [Choose a location](./location.md) (`location`): the chosen location reaches the API and changes the price; "Other area" is explicit.
- [Input validation](./input-validation.md) (`validation`): out-of-range numbers and a missing location are refused before any request.
- [Model story tabs](./model-story.md) (`story`): the four story tabs, and the measured quality figures from `/api/v1/metadata`.
