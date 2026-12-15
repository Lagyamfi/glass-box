# Qwen3-4B traces (comparison)

The Accra conversation recorded with Qwen/Qwen3-4B on 13–14 Dec 2026, kept to compare two models on
the same task. They are not in `index.json`, so the site does not load them yet.

Recorded **before** a fix to the scenario: the weather tool's description then read
`"City name, e.g. Accra"`, so the city in the tool call could have been copied from the tool text
rather than from the user's question. The Granite traces one folder up use the fixed scenario.
Re-record with `python -m glassbox.record scenarios/accra-umbrella.json --model Qwen/Qwen3-4B ...`
before drawing conclusions from a comparison.

Findings from these traces (in `accra-umbrella.internals.json`): the date's "4" depended on
"tomorrow?" and "13"; "unlikely" depended on "chance_of_rain" and "5%"; the logit lens for
"unlikely" passed through 没有必要 ("no need") around layers 19–22.
