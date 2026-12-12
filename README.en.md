# kb-ticket-agent: Enterprise Knowledge Base + Ticket Agent

> **All data is fictional and for demonstration only.** The demo is set at a fictional company ("Yushan Technology"); every document, person, ticket and evaluation question is synthetic. It does not connect to any real enterprise system.

**The problem.** An internal service-desk agent that answers employee questions from company documents — with a citation (document name + the exact source passage, clickable for verification) attached to every key claim. When the documents don't contain the answer, or retrieval confidence is too low, it refuses to guess and files a ticket instead, carrying the asker, the original question, the retrieval attempts and a preliminary category. Asking the same question again doesn't duplicate the ticket; employees can check progress at any time; overdue tickets are chased automatically, then escalated. All capabilities are exposed as MCP tools — the web console is just one client.

**Live demo:** https://kb.lazysudo.cn

## Scorecard

Synthetic environment: 12 synthetic company documents, 60 answerable + 20 must-refuse evaluation questions (full detail in [results/eval-report.md](results/eval-report.md)):

| Metric | Result |
|---|---|
| Answer accuracy (evaluation set) | 93.3% (56/60) on the development model; **86.7% (52/60)** on the deployed small-model build at the pre-registered refusal threshold 0.55 — see `deploy/results/` |
| Retrieval top-5 hit rate | 100% |
| Citation coverage | 100% of key claims carry a verifiable source passage |
| Refusal correctness (must-refuse questions) | 100% (20/20) |
| Average answer latency | 0.71 s (deployed build) |
| Cost per question | ≈ ¥0.0015 (deployed build) |

The refusal threshold was fixed before the deployment re-run (0.55) and was not tuned after seeing the results; both scorecards are kept in the repository.

## Architecture

- **Hybrid retrieval** — BM25 (character bigrams) + vector search (bge-small-zh-v1.5) fused with RRF; a refusal gate on the fused score decides answer-vs-ticket.
- **Cited generation** — answers are generated only from retrieved passages; citations point back to document + passage.
- **Ticket lifecycle** — create (deduplicated by asker + question), classify, track, chase on timeout, escalate on second timeout; full audit trail.
- **MCP server** — Q&A, ticket and status tools for any MCP client; the web console (Q&A, ticket board, scorecard) is a reference client.
- **Deployment build** — `deploy/` contains the small-model variant that runs on a 2 GB cloud VM: a standalone embedding service plus the app, with its own re-measured scorecard.

## Quick start

```bash
uv sync
cp .env.example .env        # fill in your LLM API key (any OpenAI-compatible endpoint)
uv run kbta-web  # console per README.md
```

To re-run the evaluation: `uv run python scripts/run_eval.py`.

## Notes

- The Chinese [README.md](README.md) is the full version: three-act demo walkthrough, configuration, evaluation methodology, known limitations.
- All data is fictional and for demonstration only.
