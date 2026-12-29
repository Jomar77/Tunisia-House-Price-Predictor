# Choose a location

The `Location` select lists the 40 locations the model knows (from `/api/v1/metadata`) plus `Other area`. The location the user picks must reach the API and change the estimate; only `Other area` (or an unknown name) uses the model's no-specific-location baseline, and then a note says so.

## Sub-features

- `location-list` fills the select from `/api/v1/metadata` `supported_locations`, with `Other area` last.
- `location-sent` sends the chosen label as `location` in the `/predict` request.
- `location-used` the API answers `location_used` = that label and `location_matched: true`; the card says `Location: <label>`.
- `location-moves-price` different known locations give different prices, none equal to `Other area`'s.
- `location-other` `Other area` sends `other`, the API answers `location_matched: false`, the card says `Other area (estimated without a specific location)` and `#location-note` shows `The model doesn't know this area...`.
- `location-accents` an accented label (`Cité El Wafa`) matches too.

## How to get to it (user POV)

- Open the `Location` select in the form, pick a place, press `Predict Price`.

## Driving it with control.sh

Preconditions:

- Baseline from the README; doctor shows `40 locations`.

- **Known locations.** For each of `La Marsa`, `Djerba`, `Cité El Wafa`: select it by label and submit with area 120, rooms 3, bathrooms 2, age 5. Run `control.sh drive location`. For each: select value equals the label, request `location` equals the label, response `location_used` equals the label with `location_matched: true`, card shows `Location: <label>`.
- **Other area.** Select `Other area` and submit. Request `location` is `other`, response `location_matched` is `false`, `#location-note` is visible.
- **Price moves.** The four prices in `result.json` are all different.
- **Proof.** `location-la-marsa.png`, `location-djerba.png`, `location-cit-el-wafa.png`, `location-other.png` (+ `.aria.txt`), and the request/response pairs in `network.json`.

## Gotchas

- Symptom "whatever address I choose it uses other" (reported 29 Dec 2026). The location is never lost in the request: on `main` (`16394fe` and `c4eca18`) the request carries the chosen label and this checkout's API uses it (La Marsa 208,198, Djerba 108,093, Cité El Wafa 101,598, other 107,024 EUR at area 120/3/2/5), so the journey PASSES. Driving the `16394fe` frontend against the API as it was before #29 (`bdb08ef^`) reproduced the symptom exactly: request `location` = `La Marsa`, response has only `predicted_price` and `inputs`, card says `Location: Other area (estimated without a specific location)` plus the unknown-area note. Cause: an API image older than the frontend, read as `location_matched` false. #56 (`c4eca18`) makes the card fall back to the request's location; against the old API the card now says `Location: La Marsa`, but this journey still FAILS at `API used "La Marsa"` because that API sends no `location_matched`. That failure is the signal to rebuild the API image (CLAUDE.md: rebuild the API before the frontend deploys); `control.sh live` checks the same thing on the live site.
- Pick locations by label. `Djerba`'s price is close to `Other area`'s (108k vs 107k), so a "price changed" check alone can't tell a matched location from a fallback; assert `location_matched` and the request body too.
- `columns.json` names are NFC; the API normalises input to NFC, so a label pasted in NFD still matches. Don't "fix" accents in the journey.
- The select shows only after `/metadata` answers; wait for options beyond the placeholder before choosing.
