# Failure Modes

## Rate Limit Spikes
- Detection: repeated 429 responses and elevated retry count
- Mitigation: backoff with jitter and token-bucket limiter
- Trade-off: slower completion during upstream contention

## HTML Layout Changes
- Detection: parse warning spikes and missing key fields
- Mitigation: selector fallbacks and warning capture
- Trade-off: occasional partial records during drift windows

## Scraper Crash Mid-Job
- Detection: in-progress states with stale updates
- Mitigation: resume via checkpoints and skip completed URLs
- Trade-off: incomplete batch until rerun
