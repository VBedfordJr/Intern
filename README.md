# B-HNN
HNN Charge Particle Evolution in E&amp;B fields

# Preferred way to run framework

Change parameters at run_experiments.py and run

python run_experiments.py

The experiment orchestrator now exposes a `FIELD_TYPE` option controlling how
the learned vector field is decomposed. Valid values are `"full"`,
`"solenoidal"`, or `"conservative"`. The chosen value is forwarded to both
`train.py` and `analyze.py`.
