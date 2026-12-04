#!/bin/sh
# Run the engine's test suites. Each test module runs in its own process: test_branch registers the rescue
# texts in the shared prompt tables, which would otherwise change the template hash test_regimes checks.
# Run from engine/. No API keys are needed, and none are used: the tests unset them.
PY=${PYTHON:-python3}
fail=0
for m in netform_regimes.tests.test_regimes netform_regimes.tests.test_branch \
         netform.tests.test_netform netform.tests.test_soi netform.tests.test_main_package; do
  out=$(env -u ANTHROPIC_API_KEY -u OPENAI_API_KEY -u GEMINI_API_KEY -u OPENROUTER_API_KEY "$PY" -m unittest "$m" 2>&1) || fail=1
  printf '%-40s %s\n' "$m" "$(printf '%s\n' "$out" | grep -E '^(Ran|OK|FAILED)' | tr '\n' ' ')"
done
[ $fail -eq 0 ] && echo "all suites passed" || { echo "SOME SUITES FAILED"; exit 1; }
