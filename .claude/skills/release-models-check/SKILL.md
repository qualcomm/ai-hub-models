# Release Models Check

Double-check the model list of the release that just shipped, explain what was
held back, and draft the model lines of the release notes. The release czar reads
your reply in Slack before posting the release notes.

**Budget: about 20 tool calls. Batch queries.**

## Context Variables

Injected via the workflow prompt:
- `RUN_ID` — this workflow run
- `ARTIFACT_NAME` — artifact with `released_models.json` and `summary.txt`
- `RELEASE_VERSION` — the release that just shipped, e.g. `0.69.0`
- `PREVIOUS_VERSION` — the release before it

## Critical Rules

- `released_models.json` comes from the two published release manifests. It is the
  source of truth. Never put a model in the draft release notes unless it is in its
  `new` list, and never drop one that is.
- Models under `unpublished` did not ship. Never describe them as released.
- If something you find disagrees with the JSON, say so at the top of the reply
  under "Needs a look"; don't silently correct the list.
- Do not post to Slack or GitHub. Write the reply file (Step 4); a downstream job
  posts it in the Slack thread.
- Keep the reply under 3,500 characters.

## Sandbox Gotchas

- **Writing files**: use the `Write` tool. If it is denied, use one Bash call:
  ```
  python3 - << 'PYEOF'
  from pathlib import Path
  Path("/tmp/breeze_release_models.md").write_text("""...""")
  PYEOF
  ```
- **No pipes, `;`, `&&` or newline-chained commands in Bash.** One command per
  call; use `--jq` and `--limit` instead of `| head`.
- **Quote `gh api` URLs containing `&`.**
- Always pass `--jq` to `gh api`, and never use `!=` in it (bash mangles `!`).

## Step 1: Load the comparison (1-2 calls)

```
gh run download $RUN_ID -n "$ARTIFACT_NAME" -D /tmp/release-models
```
Then read `/tmp/release-models/released_models.json` and `summary.txt`. The czar
already sees `summary.txt` in Slack; don't repeat it.

## Step 2: Context for each new and removed model (batch)

For each model in `new` and `removed`, find the PR that published or demoted it:
```
gh api "repos/qcom-ai-hub/ai-hub-models-internal/commits?path=src/qai_hub_models/scorecard/models/<id>/internal-config.yaml&per_page=3" --jq '.[] | {date: .commit.committer.date, msg: (.commit.message | split("\n")[0])}'
```
For new models, read `src/qai_hub_models/models/<id>/manifest.yaml` in the checkout
(`name`, `headline`, `use_case`, `source_repo`) for a one-line description.

## Step 3: Why held-back models didn't ship (batch)

For `unpublished` models, run the same commits query and keep only the ones whose
config changed after the previous release, i.e. the ones the czar might expect in
this release. For each, give its `status` and the likely reason from the latest
commit (for example "added in #5240, waiting on scorecard data"). Skip models
that have been unpublished for longer.

If any model in `new` or `removed` has `"website_ok": false`, check for an
unmerged website data PR:
```
gh pr list --repo qcom-ai-hub/tetra-public-website --state open --search "Update Performance Data in:title" --json number,title,url --limit 5
```

## Step 4: Write the reply

Write `/tmp/breeze_release_models.md` in **Slack mrkdwn** (`*bold*`, `` `code` ``,
`<url|text>` links, `•` bullets; no `#` headings, no markdown tables):

```
*Release v<RELEASE_VERSION> model check* (Breeze)
*Needs a look* — only if something disagrees with the list or a page is missing; otherwise omit.
*Context*
• `<id>`: <what it is>, published in <PR link>
• Held back: `<id>` (<status>): <reason>
*Draft for the release notes*
```

Then the draft itself in a code block, in the GitHub-release style used for past
releases:
````
```
## New models
- `basicvsr_pp` (BasicVSR++, video super-resolution)

## Removed models
- `foot_track_net` (Person-Foot-Detection)
```
````
Omit a section that would be empty. Link PRs as
`<https://github.com/qcom-ai-hub/ai-hub-models-internal/pull/N|#N>`.
