# bambi-workflow evaluations

- **Triggering:** `trigger_eval_set.json` holds the prompts, `trigger_results-2026-10.json` the results: 21 of 21 behave as intended, three runs each.
- **Agent behaviour: not evaluated yet.** The two scenarios in `iteration-1/` have prompts and assertions, but nobody has compared an agent with and without the skill.
- **Code:** `evals/smoke/test_bambi_workflow.py` runs both example notebooks with a small sampling budget. `test_bambi_reporting.py` checks the report.
