# hssm-workflow evaluations

- **Triggering:** `trigger_eval_set.json` holds the prompts, `trigger_results-2026-10.json` the results: 13 of 13 behave as intended, three runs each.
- **Agent behaviour: not evaluated yet.** The scenario in `iteration-1/` has a prompt and assertions, but nobody has compared an agent with and without the skill.
- **Code:** `evals/smoke/test_hssm*.py` checks the choice/RT adapter, the notebook's logic, the report, and the densities against the independent `hddm-wfpt` implementation. The full notebook run is opt-in (`BAYGENT_TEST_HSSM=1`).

One synthetic dataset doesn't show parameter recovery or joint calibration.
