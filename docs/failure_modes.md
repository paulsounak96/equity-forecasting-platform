# Failure modes

- Market fetch failure: the API returns an error; there is no fabricated price history.
- Missing Reddit credentials or source failure: Reddit contributes no posts and coverage falls.
- Finviz or EDGAR failure: numeric fields or filing records remain missing. EDGAR also requires `SEC_USER_AGENT` with a real contact identity.
- Stale caches: source adapters use bounded cache lifetimes. The cache timestamp is not the same as the observation timestamp.
- Missing historical alternative data: live augmented direction forecasting is disabled. Repeating today's snapshot across past rows would leak information.
- Model fitting failure: some value model functions fall back to a last-value forecast. Current outputs do not label that fallback per model, so error metrics should be interpreted cautiously.
