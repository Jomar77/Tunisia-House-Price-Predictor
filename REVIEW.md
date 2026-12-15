# Review policy

The reviewer agent reads this file before it reviews a pull request. The agent that wrote the PR never reviews it.

## What to look for, in this order

1. **Bugs**: wrong behaviour, unhandled errors, off-by-one, broken edge cases, race conditions, code that the tests do not actually exercise.
2. **Security and privacy**: secrets in the diff, auth or rate-limit bypass, injection, CORS/CSP loosening, user data logged or exposed, new outbound calls.
3. **Data**: schema or migration changes, anything that deletes or rewrites stored data, backwards compatibility of APIs the frontend uses.
4. **Tests**: does a test fail without this change? Were existing tests weakened, skipped or deleted?
5. **Fit**: does it follow CLAUDE.md and the existing layering? Is anything copied from a bad pattern elsewhere in the repo?

## Severity

- **Important**: must be fixed before merge. Bugs, security, data loss, weakened tests, a missing test for a bug fix.
- **Nit**: style or naming. Report at most 5. Never block on a nit.

## One-way doors (the author waits for Jom, see CLAUDE.md "Merge policy")

Database migrations, auth/OTP/session code, secrets or env handling, CORS/CSP/headers, rate limiting, deploy and infra config (Dockerfile, compose, vercel.json, workflows), major dependency upgrades.

## Ignore

Generated files, lockfiles (except to note a new dependency), formatting already enforced by the linter.

## Output

```
VERDICT: PASS | BLOCK | ONE-WAY-DOOR
Important:
- file:line - problem - suggested fix
Nits (max 5):
- ...
Proof checked: <tests run / screenshots looked at, or "none provided">
```
