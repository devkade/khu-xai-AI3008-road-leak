# Replay: E1-E8 against design D

**These are estimates.** All eight real changes touched documents only (`docs/experiment.md`, `GLOSSARY.md`,
`docs/logic.md`, `AGENTS.md`); none of them touched code, because the code for Steps 2-9 does not exist yet
(READ: `/tmp/rd/changes/E*.txt`, the diffstats list only `.md` files). What follows is what WOULD have to change in
design D if the same rule change arrived after the structure was built. Paths are design D paths under
`src/roadleak_d/`. Counts exclude the document itself.

| event | what it changes | design D files | count | why |
|---|---|---|---|---|
| E1 fix the summary range in the pilot (Step 3), report the main-model range as a side analysis | where a value is first set and which tag owns it | `provenance/prereg.py` (SOURCE_TAG row), `provenance/run.py` (`summary_range_ks`), `provenance/lock/schema.py` (`summary_range_sha256`), `provenance/lock/write.py`, `provenance/lock/verify.py`, `provenance/lock/read.py`, `analysis/` (side range), `skeleton/tests/test_seams.py` | 8 | the owning tag is one row of one table, but the hash of the value travels through write, verify and read |
| E2 judge "no response" per method, not from the average | verdict rule only | `analysis/verdict.py`, its test | 2 | `verdict.py` is a pure function of a verdict input; nothing else reads the rule |
| E3 separate observation (verdict 2) from attribution (verdict 1) | verdict rule only | `analysis/verdict.py`, its test | 2 | same |
| E4 drop differential from the verdicts, judge order by order margin | verdict rule and one column of the analysis output | `analysis/verdict.py`, `analysis/` (differential becomes a side table), tests | 3 | `VerdictInput` loses a field; the scoring shards are untouched because they never held differential |
| E5 widen exposure to "leaked part larger than the noise" | the definition of one scalar | `imputation/__init__.py` (`leaked_part_size`), `analysis/` (exposure), `paths.py` if a new check file appears, tests | 3-4 | the size is computed in one function and consumed as a scalar; the Step 2 ranking comparison lives in a stub |
| E6 restrict reversal verdicts to order-certain pairs | a new artifact, a new locked value, a new verdict gate | `analysis/pairs.py`, `provenance/lock/schema.py` (`OrderCertainPairs`, `pairs_sha256`), `provenance/lock/write.py`, `provenance/lock/verify.py`, `provenance/lock/read.py`, `provenance/prereg.py` (N in SOURCE_TAG), `provenance/run.py` (`order_certain_min_n`), `analysis/verdict.py`, `paths.py`, tests | 10 | the heaviest event: a value that is produced in Step 5, locked in Step 6, read in Step 7-9 crosses every seam. Design D already has all ten pieces, which is why E6 is the event the structure was shaped around |
| E7 write down why equivalence bound 0.03 has no basis | prose | none (`docs/experiment.md` only) | 0 | the bound is a float in `lock.json`; its justification is not code |
| E8 name outputs by content under `out/run-NNN/` | every output file name | `paths.py`, `AGENTS.md` | 2 | this is the whole reason `paths.py` exists. Design C measured 12 files for the same event because its names were string literals spread over the package (READ: design-C `replay.md` weakness 7) |

Totals: E1 8, E2 2, E3 2, E4 3, E5 3-4, E6 10, E7 0, E8 2.

Two honest notes.

1. Most of E2, E3, E4 lands in `analysis/verdict.py`, which is a stub in this skeleton. The counts for those rows
   are therefore the least trustworthy; they assume the verdict table is one pure function of a `VerdictInput`.
2. E6 touching ten files is not a failure of the structure. The rule itself crosses Step 5, Step 6 and Step 9, and
   each of those seams has a reason to exist. A design with fewer files here would have to merge writing, locking
   and reading of the same value, which is what the attacks under I7 exploit in the old code.
