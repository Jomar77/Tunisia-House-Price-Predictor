# Input validation

The number fields carry the model's trained ranges from `/api/v1/metadata` as `min`/`max`, and every field is `required`. Out-of-range numbers or no location stop the submit in the browser, so no request is sent. Numbers the browser allows but the API refuses come back as a 422 whose message shows next to that field.

## Sub-features

- `validation-range` a number outside `input_ranges` (e.g. area 10, min 51) blocks the submit with the browser's message; no `/predict` request.
- `validation-location` the placeholder `Select a location...` blocks the submit; no request.
- `validation-api-field` an API 422 about one input shows under that input with `aria-invalid` (covered by `PredictionForm.test.tsx`, not reachable from the browser while the ranges match).

## How to get to it (user POV)

- Type a value outside the range, or leave Location on `Select a location...`, and press `Predict Price`.

## Driving it with control.sh

Preconditions:

- Baseline from the README; `/api/v1/metadata` `input_ranges.area.min` is 51.

- **Area too small.** Area `10`, location `Hammamet`, press `Predict Price`. Run `control.sh drive validation`. The `Area (m²)` input has `min="51"` and a non-empty `validationMessage` (Chromium: `Value must be greater than or equal to 51.`); `network.json` has no `/predict` call.
- **No location.** Valid numbers, location `Select a location...`, press `Predict Price`. The select's `validationMessage` is non-empty (`Please select an item in the list.`); still no `/predict` call.
- **Proof.** `validation-area.png`, `validation-location.png` (+ `.aria.txt`) and `result.json`.

## Gotchas

- The form's own messages (`Area must be between ...`, `Please select a location.`) never show in a real browser: native `min`/`max`/`required` validation stops the submit event first. Assert the native `validationMessage` and the absence of a request, not the custom text.
- The native bubble is not in screenshots or ARIA snapshots; `result.json` holds the message.
- Proving "no request" needs a short wait (500 ms) after the click; there is nothing to wait for.
- `FALLBACK_RANGES` apply only until `/metadata` answers; drive after the select has options.
