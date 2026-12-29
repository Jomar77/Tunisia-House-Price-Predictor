# Predict a price

A user types area, rooms, bathrooms and age, picks a location and presses `Predict Price`. A card titled `Estimated price` shows the estimate in the API's currency, its 90% range, and a summary of the inputs used.

## Sub-features

- `predict-submit` sends the typed numbers and chosen location to `POST /api/v1/predict`.
- `predict-card` shows `<currency> <price>`, `90% range: <currency> <low> to <currency> <high>` and the input summary.
- `predict-phone` works the same at 390px, where the story panel stacks above the form.

## How to get to it (user POV)

- Open the site; the form is the right panel (below the story on a phone).
- Fill the four number fields, choose a location, press `Predict Price` (or Enter in a field).

## Driving it with control.sh

Preconditions:

- Baseline from the README; doctor shows `quality=yes` and `currency EUR`.

- **Fill and submit.** Area `120`, rooms `3`, bathrooms `2`, age `5`, location `Hammamet`, press `Predict Price`. Run `control.sh drive predict`. `network.json` has one `/predict` POST whose request carries exactly those values.
- **Card.** The `Estimated price` region shows the API's `currency` and `predicted_price` rounded with thousands separators, a `90% range:` line with `price_low < predicted_price < price_high`, and `Area: 120 m²` ... `Location: Hammamet`.
- **Phone width.** The journey resizes to 390x844, submits the same inputs again and gets the same estimate.
- **Proof.** `predict-1280.png` and `predict-390.png` (+ `.aria.txt`) show the card; `result.json` is `ok: true`.

## Gotchas

- Resizing across 768px clears the result card: `SplitLayout` keys the `PanelGroup` on the breakpoint, so the form remounts and the mutation result is lost (`result.json` records it as a note). Predict again after a resize; don't assert a card survives a resize until that's changed.
- Prices are formatted with the browser locale (`toLocaleString(undefined)`); the Docker Chromium is `en-US`. Under another locale the separators differ.
- `Predict Price` reads `Predicting...` and is disabled while the request runs; wait for the region, not a sleep.
- The currency comes from the API (`EUR` today). Never assert `TND`.
