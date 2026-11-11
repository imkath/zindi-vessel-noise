# Write-up scripts

Rebuild every table and figure of sections 8 to 10 from the released recordings and declared external data:

    .venv/bin/python writeup/evidence.py        # event types by site, example panels
    .venv/bin/python writeup/activity_index.py  # relative transient activity by site and hour, weekday/weekend
    .venv/bin/python writeup/ablations.py       # spectral and temporal ablations, feature attribution

Outputs go to `outputs/writeup/`. No script reads `Test.csv`.
