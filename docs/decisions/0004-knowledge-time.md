## ADR 004: Knowledge time and the as_of gate
### Context
- A lap that ends at 14:32:10 can't be used for a decision at 14:32:05. In a historical dataset every row looks equally available, so this mistake is easy to make and hard to notice.
- FastF1's archive says when a lap ended, but not when its time was published.
### Decision
- Every raw row has two timestamps: `event_time_utc` (when it happened) and `knowledge_time_utc` (when it could be known).
- `knowledge_time_utc` is `event_time_utc` + 2 s, for laps and for weather. Each row stores the name of the rule that produced it.
- `as_of(df, t, mode)` is the only gate. It keeps rows with `knowledge_time_utc <= t`, then the latest row per key, so a later correction replaces the original only once it is known.
- The modes are:
  - `ROWS_ONLY`: the gate described above. The default.
  - `NONE`: no time filter. This is what a pipeline without a gate would see, and it exists for the leakage experiment.
  - `ROWS_AND_FITS`: would also restrict what fitted steps have seen. It raises `NotImplementedError`, as nothing is fitted inside a race yet.
- The mode is passed as an argument instead of being read from the config inside `as_of`. Both arms of the experiment can then run in one process, and it is easy to test. `pit_mode` in the config is only the default for `f1se train`.
### Is 2 s enough?
- I checked the rule against the timing messages in my FastF1 cache for all 24 races of 2024. I matched 25,907 laps to the message that published their lap time.
- The median delay after `event_time_utc` was 0.19 s and the 99th percentile was 0.67 s. One lap took longer than 2 s.
- This was a one-off check, not part of the pipeline. It doesn't include the time a message takes to reach a user, as the archive doesn't record that.
### Consequences
- Features never filter by time themselves. `test_no_future_leakage` corrupts every row known after t and checks that no feature changes. If the gate is removed, the test fails.
- **Negative:** knowledge time is derived from a rule, not observed.
- **Negative:** the gate works on rows. A value inside a row that was filled in later, such as `deleted`, still gets through. The [post-mortem](../leakage-postmortem.md) measures that.
