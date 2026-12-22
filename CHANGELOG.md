# Changelog

## 0.6.0

- Focus excerpts when the token budget is tight. With a Jev provider, the best passages are read part by
  part and the budget goes to the lines and sentences that carry evidence, instead of to whole passages. On
  200 QASPER questions this kept 59% of the marked evidence against 41% in 500 tokens, and 77% against 63%
  in 1,000. **This changes default output**; `--no-focus` (`focus=False`) returns whole passages. Local mode,
  custom scorers, `--sample` and `--per` are unchanged, and local servers need `--focus`.

Finish adopting jevkit-runtime 0.4 ([#5](https://github.com/keltokhy/jselect/issues/5)). Still
`jevkit-runtime>=0.4.2,<0.5.0`; cached scores keep their keys and are reused.

- Spend through the runtime's `Budget`. The up-front refusal now estimates input tokens as the runtime
  does, instead of UTF-8 bytes plus 1,024, and during the run each request's price is set aside before
  it is sent, so concurrent requests can no longer overshoot `--budget`.
- Split batches by the provider's published request limits, instead of hard-coded byte limits that also
  applied to local servers.
- Take the pinned model from the runtime's catalog rather than pinning `jev-1.13.0` here; the pin is
  unchanged.
- Validate relevance scores as the runtime validates a Noul answer.
- Add `run` to a semantic `Selection` and its JSON: the runtime's provenance record (who answered, the
  question as sent, calls, tokens, cost, budget). Mixed model versions are reported in `warnings`.
  `stats` keeps its keys.
- `select()` and `select_per()` inside a running event loop, such as a notebook's, now run on a thread
  instead of raising.

## 0.5.0

- Move onto jevkit-runtime 0.4 (`>=0.4.2,<0.5.0`), so jselect installs beside the other JevKit tools.
  Passages are asked as the runtime's packed requests, with questions typed as `Noul`; a passage's
  score is still stored on its own and reused whatever batch it is later asked in, and the runtime
  closes the answer store it opens. The store is the runtime's `answers.v3.sqlite`, so scores cached
  by 0.4.0 are asked again once. ([#5](https://github.com/keltokhy/jselect/issues/5))
- Ask a joint-read server (`--api diffusiongemma`) about one passage per call. It answers each passage in
  the light of the others in its call, and jselect stores scores per passage, so a score given beside one
  batch could be reused in another. Scores cached this way by earlier versions are no longer used; other
  providers are unaffected. ([#4](https://github.com/keltokhy/jselect/issues/4))

## 0.4.0

- Add `--api gliner`, a local [GLiNER2.5-Decide](https://huggingface.co/fastino/GLiNER2.5-Decide)
  server (`JEV_GLINER_URL`, port 8082). Requires `jevkit-runtime>=0.3.2`.

## 0.3.1

- The tool itself is unchanged from 0.3.0; this release brings its README on PyPI up to date.
- Document the local decision servers in the README, and add a security policy.

## 0.3.0

- Add `--api diffusiongemma` and `--api laya` for System One servers running on your own machine,
  through `jevkit-runtime` 0.3: chosen only by name, no key needed, and metered at zero API fees
  unless `JEV_PRICE_PER_MTOK` is set. The runtime's `docs/` explain how to run the servers.

## 0.2.0

- Score passages through the shared `jevkit-runtime` 0.2. Relevance decisions are stored per passage and
  task in the shared answer cache at `~/.cache/jev/answers.sqlite` instead of a separate score database;
  earlier score caches are not read. Provider error bodies are still withheld from output.
- Add `--sample representative` (`sample="representative"` in Python) with `--seed`: a random draw of relevant
  passage occurrences without replacement, reporting population and sample sizes for measurement use.
  Default selection and its output are unchanged.
- Add `--per FIELD` (`select_per`, `aselect_per`, `Index.select_per`): one shared scan that scores each
  distinct text once, then a separately budgeted context for each value of a field, written as JSON Lines
  in order of first appearance. Values are compared as text. Works with both selection rules.
- Make representative fitting and stopping independent of filenames, record positions, and citation
  lengths by budgeting content-ID headers. Preserve location headers when they fit that allowance and
  keep full source references in JSON. Reserve draw counts before splitting and scoring passages.
- Surface sampling and per-group warnings on stderr even with JSON output, label local sample
  populations as keyword-matching, and give full-population scans supported budget-refusal advice.
- Return an empty context per value for `--tokens 0 --per`, and reject CLI `--seed` without `--sample`.
- Clarify reproducibility conditions, the budget-dependent passage population, the limits of `--against`
  follow-ups and budget stopping, and what to check and report when using a sample in a paper.

## 0.1.1

- Default semantic and custom selection to full scans so lexical retrieval does not silently exclude relevant evidence.
- Keep lexical prefiltering available as an explicit option, with updated CLI help, documentation, and regression tests.

## 0.1.0

- Initial release of source-linked evidence selection within a token budget.
