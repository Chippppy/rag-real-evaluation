# Threat model

| Threat | Mitigation | What remains |
|---|---|---|
| SQL injection through a query | Parameterised queries; full-text terms are reduced to lexemes and quoted | None known; tested with hostile input |
| One tenant reading or changing another's passages | Row-level security with a role that cannot bypass or disable it | The application must set the tenant from an authenticated identity |
| Database exposed to the network | The compose file binds to 127.0.0.1 only | Default password: for local use, never deployment |
| Instructions planted in documents | The corpus is fixed at a reviewed commit; no answers are generated | A system that feeds passages to a model needs its own defences |
| Model servers reachable by others | Bound to 127.0.0.1; started and stopped by the run | Other local users can reach them while running |
