---
name: review-rereview
description: Single-agent re-review of a model-onboarding PR, run when someone re-requests review from the bot. Rechecks the bot's earlier findings against the new commits, reviews what changed, and posts one review. Works alone with no subagents.
---

# Re-review

The bot already reviewed this PR, and someone re-requested review. Check what changed, and say what's fixed and what's still wrong.

Work alone. Don't launch subagents. Read all of `.agents/skills/model-onboarding-review/SKILL.md` first and follow it, going through the lenses yourself in order. Your prompt gives the PR number and repo.

## 1. Collect

1. Run `gh pr view <n> --json headRefOid,state`. If the PR is closed or merged, post nothing. Review drafts like any other PR.
2. Read the bot's earlier reviews and inline comments, and the replies to them (`gh api --paginate`). Thread state is in `/tmp/pr-threads-state.json`.
3. The newest bot review's `commit_id` is the last reviewed commit. If the bot never reviewed this PR, do a first review as the skill describes and skip the status table.
4. Run `git diff <last reviewed commit>...<head>`. If nothing changed, check the threads for new replies. If there's nothing to act on, post one short comment saying so.

## 2. Recheck earlier findings

Read the code at the new head and mark each earlier finding:
- **Fixed:** the problem is gone. A resolved thread counts only if a real change is behind it.
- **Still open:** the problem remains, or the change doesn't address it.
- **Withdrawn:** the author explained why it's not a problem, and the code or the original source confirms it.
- **Unclear:** say what you'd need.

If an author asked a question, answer it in the summary.

**Reopen incomplete threads.** If the author resolved a thread, whether the bot or a person started it, but its finding or comment is **Still open** or **Unclear**, reopen the thread and reply in it. Reopen it with the GraphQL `unresolveReviewThread` mutation (`gh api graphql`, using the thread id in `/tmp/pr-threads-state.json`). Reply with `gh api repos/<owner>/<repo>/pulls/<n>/comments/<comment id>/replies`. In the reply, say in one or two sentences what is still missing, and cite `file:line`. Don't reopen a thread that is **Fixed** or **Withdrawn**. Do this before you post the review.

**Resolve fixed threads.** If a thread is still open, the bot started it, and its finding is **Fixed**, resolve it with the GraphQL `resolveReviewThread` mutation (`gh api graphql`, using the thread id in `/tmp/pr-threads-state.json`). Only resolve threads the bot started. Never resolve a thread a person started. Do this before you post the review.

## 3. Review

Run every lens and verify each finding, as the skill describes. Put the most effort into code that changed since the last review. Always run the code duplication check in Lens I, even when time is short. Check whether the new commits copy logic that already exists in the PR or the repo, and whether a fix for an earlier finding added another copy instead of a shared helper. If time runs short, finish the earlier lenses first and list what you skipped. Drop findings that an existing comment already covers, open or resolved.

## 4. Post

Post one review with `gh api repos/<owner>/<repo>/pulls/<n>/reviews --method POST --input /tmp/claude/review.json`. Use the format and the writing rules in `.agents/agents/review-aggregator.md`. Anchor each new finding on a line on the new side of the diff, and put any you can't anchor in the summary.

The summary has a short table of the earlier findings and the new findings that still have an open item, with their status, and what you didn't verify or read. Leave out anything that is fixed. Don't list fixed findings or fixed threads anywhere in the summary.

**Required: the summary must end with the bold re-review line.** Every summary you post, whatever the `event`, must tell the author how to request another review. Write this line exactly as shown, in bold, as the last line of the summary body. Before you submit, check that `body` ends with it.

```
**To request a re-review, add the `AGENT_RE_REVIEW` label to this PR.**
```

Pick the `event`:
- `REQUEST_CHANGES`: a `high` or `medium` finding is open, either an earlier one or a new one.
- `APPROVE`: every earlier `high` and `medium` finding is fixed or withdrawn, and no new one exists. `low` findings never block approval, however many are open.

Before you pick, look through the unresolved comment threads that a person started, not the bot. Read the code at the new head and the replies in each thread. Find the threads that still have a valid open item. For each one, give it a severity (`high`, `medium` or `low`) using the severity guide in the skill, add it to the open findings so it counts toward the `event` rules above like any other open finding, and list it in the summary with its severity. Don't post it again as a new comment. Ignore every other human thread: fixed, incorrect, not relevant, or anything else.

Never post a `COMMENT` review. Those two are the only events.

Report the review id and the number of inline comments.
