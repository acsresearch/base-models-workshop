# Base models, hands-on 🏴‍☠️

A ~90-minute workshop on working with **LLM base models** — the raw next-token
predictors behind chat models — using the [ACS base-model platform](https://infra.acsresearch.org).
You'll go from *"what even is a base model"* to **reading a model's activations
and steering it to talk like a pirate**, all over a plain HTTP API. No GPU, no
local setup.

## ▶️ Start here (Google Colab)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/acsresearch/base-models-workshop/blob/main/workshop_student.ipynb)

1. Click the badge — the notebook opens in Colab (nothing to install).
2. **Get access:** at a live workshop, use the invite link your instructor
   shares — it's instant. Otherwise sign up at
   [infra.acsresearch.org](https://infra.acsresearch.org): during the private
   beta an admin reviews new sign-ups and emails you once you're approved.
   Either way, copy your API key when it's shown (just once).
3. Run the cells top to bottom; fill in the ones marked **✏️ EXERCISE** — we do
   those together.

## What's here

| File | For |
|---|---|
| [`workshop_student.ipynb`](workshop_student.ipynb) | **participants** — exercise cells left as `TODO`s |
| [`workshop_solutions.ipynb`](workshop_solutions.ipynb) | instructor — every cell filled in |
| `build.py` | source of truth — regenerates both notebooks (`python build.py`) |

## What you'll do

1. **Why base models** — simulator view, no persona, the distribution as the object of study
2. **Talking to one** — completions, sampling (temperature), logprobs, scoring text with `echo` + `prompt_logprobs`
3. **Reading its mind** — pull the residual-stream activations over the API
4. **Steering it** — build a "pirate" direction (difference of means) and add it back mid-generation
5. **Finale** — build a steering vector for a style *you* choose
6. **🎁 Bonus** (optional / take-home) — negative steering, a steering-free
   logprob probe, and open-ended ideas to explore on your own

## Learn more

- Full API + activation docs: <https://infra.acsresearch.org/tutorial>
- The platform serves open base models behind an OpenAI-compatible
  `/v1/completions`, plus activation harvesting & steering.

*Editing: change `build.py`, run `python build.py`, commit both `.ipynb`.*
