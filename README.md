# ACE — Agentic Credibility Estimation

ACE rates the credibility of news sources with LLM agents. Given a domain or
URL, it estimates factuality (`0` very high … `10` very low) and political bias
(`-10` left … `10` right) on the scales of
[Media Bias/Fact Check](https://mediabiasfactcheck.com) (MBFC).

## Getting started

Requires Python 3.13. Rating new sources also needs API keys for the LLM
providers you use and a [scrapeMM](https://pypi.org/project/scrapeMM/) server
for web search and page fetching (see `.env.example`); browsing the stored
ratings needs neither.

```bash
python3.13 -m venv venv && source venv/bin/activate
pip install -r requirements.txt && pip install -e .
cp .env.example .env   # then fill in the keys
python -m ui           # then open http://127.0.0.1:8000
```

## Contents

- **Multistage methods** (`ace/credibility_estimation/methods/multistage/`):
  five sub-agents with web search each rate one dimension of factuality or bias.
  The score is their mean or a trained regression's prediction.
- **Baselines** (`ace/credibility_estimation/methods/baselines/`): a single
  agent without tools rates a source from its scraped homepage (ad-hoc) or from
  its URL alone (prompt-only).
- **Regressions** (`models/`): two regressions that combine the factuality
  dimensions, fitted on Claude Haiku 5.5 and Gemini 4 Argon runs. `scripts/`
  fits new ones from an experiment run.
- **Experiments** (`ace/experiment/`): runs a method over a CSV of sources and
  scores it against the ground truth (`python -m ace.experiment <config>`,
  schema in `ace/experiment/app.py`). MBFC does not allow republishing its
  ratings, so `data/datasets/` only holds two dummy datasets showing the format.
- **Batch rating** (`ace/rating/`): rates a list of sources into the database
  (`python -m ace.rating ratings/conf/example.yaml`).
- **Database** (`data/ace.sqlite`): 2,688 multistage factuality ratings by
  Claude Haiku 5.5 and Gemini 4 Argon of sources MBFC does not rate. The schema
  is in `ace/db/`.
- **Web UI** (`ui/`): rate a source, browse the stored ratings and view their
  statistics (`python -m ui`, then open http://127.0.0.1:8000).
- **Support code** (`ace/scoring/`, `ace/socials/`): binning of scores into
  labels with evaluation metrics, and URL parsing.
