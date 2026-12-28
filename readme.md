<img src="logo.svg" alt="Claim Prioritization Prototype logo" width="96">

# Claim Prioritization Prototype

A tool for fact-checkers and journalists to efficiently identify and prioritize checkworthy social media claims using AI-powered criteria. 

**Try it live: [ut-claim-prioritization.streamlit.app](https://ut-claim-prioritization.streamlit.app/)**

This prototype accompanies our CSCW 2025 paper:

> Houjiang Liu, Jacek Gwizdka, and Matthew Lease. 2025. Exploring Multidimensional Checkworthiness: Designing AI-assisted Claim Prioritization for Human Fact-checkers. *Proceedings of the ACM on Human-Computer Interaction* 9, 7 (October 2025), 1–49. https://doi.org/10.1145/3757473

A preprint is available on [arXiv](https://arxiv.org/abs/2412.08185).

![Claim Prioritization Tool](claim_prioritization_UI.jpg)

## Overview

This application was developed by [the AI and Human-Centered Computing Group](https://ai.ischool.utexas.edu/) at the University of Texas at Austin. It explores how fact-checkers and journalists can use different claim criteria to prioritize checkworthy content for fact-checking.

The prototype uses three models to analyze, rank, and filter hundreds or thousands of social media claims based on various criteria, including verifiability, potential falsehood, public interest, and potential for harm.

## Quick Start

```bash
# Set up environment
conda create -n checkworthiness python=3.12
conda activate checkworthiness

# Install dependencies
pip install -r requirements.txt

# Run the application
streamlit run 👋Introduction.py
```

## AI model for custom criteria (optional)

Ranking, filtering, search, and the built-in criteria work without an API key. Only custom criteria need an AI model, and you don't need a TACC account: you can use any service that meets the requirements below.

Create `.streamlit/secrets.toml` (git-ignored) with your service's details:

```toml
LITELLM_API_KEY = "your-key"
LITELLM_BASE_URL = "https://your-provider.example/v1"
LITELLM_MODEL = "model-name"
```

The current setting uses LiteLLM, but it works with any compatible service. **Set all three unless you use TACC**. The current app otherwise sends requests to TACC.

| Service | `LITELLM_BASE_URL` |
| --- | --- |
| [Together AI](https://docs.together.ai/docs/logprobs) | `https://api.together.ai/v1` |
| [Fireworks AI](https://docs.fireworks.ai/tools-sdks/openai-compatibility) | `https://api.fireworks.ai/inference/v1` |
| Your own [vLLM](https://docs.vllm.ai/) server | `http://localhost:8000/v1` (any text works as the key unless you set one) |
| TACC (UT Austin; the default) | Not needed. The default model is `DeepSeek-V3.2`. |

We have tested the app only with TACC. The other services document the features it needs, but support varies by model.

### Choosing a model

The app scores each claim by how likely the model is to answer "yes", so the model must:

- be available through an OpenAI-compatible chat completions API
- return token probabilities (`logprobs` with `top_logprobs` of 5)
- answer directly, without writing out its reasoning first

Many reasoning models don't meet these requirements. To check yours, run this from the project folder. It should print a number between 0 and 1:

```bash
python -c "import prompt_template as p; print(p.yes_probability(p.get_client(), p.get_model(), 'Is the sky blue?'))"
```

Each custom criterion sends one request per claim (522 with the included data), and your provider may charge for them. Scores from different models are not comparable.

## Deployment

The [live app](https://ut-claim-prioritization.streamlit.app/) runs on [Streamlit Community Cloud](https://share.streamlit.io) and updates automatically when `main` changes. To deploy your own copy:

1. Sign in with GitHub and choose **Create app**.
2. Select your fork of this repository, the `main` branch, and `👋Introduction.py` as the main file.
3. Under **Advanced settings**, choose Python 3.12. To enable custom criteria, paste [the settings above](#ai-model-for-custom-criteria-optional) into **Secrets**. A model running on your own computer (`localhost`) won't be reachable from there.
4. Choose **Deploy**.

Anyone who can open your app can create custom criteria using your key. For a public app, use a separate key with a spending limit, or leave the key out.

## Features

#### 1. Weighted Ranking

Personalize the importance of different claim criteria to rank all claims. Claims that match your prioritized criteria will appear at the top of the list.

- Adjust weights for built-in criteria like verifiability, potential falsehood, public interest, and harm
- Tweak the ranking algorithm to match your specific fact-checking priorities
- See immediate results as you adjust the weights

#### 2. Faceted Searching

Filter claims based on specific criteria to focus on the most relevant content.

- Toggle criteria on/off to include or exclude claims
- Select probability ranges to filter
- Visualize the distribution of claims across probability ranges

#### 3. User-customized Criteria

Create your own personalized criteria beyond the default options using natural language descriptions.

- Define new criteria in plain language (e.g., "propaganda," "urgent," "difficult to check")
- Use an AI model to analyze all claims against your custom criteria
- Add your custom criteria to the ranking and filtering system

#### 4. Claim Selection and Export

Select and save claims of interest for further investigation.

## Citation

If you use this prototype in your research, please cite:

```bibtex
@article{liu2025checkworthiness,
  title     = {Exploring Multidimensional Checkworthiness: Designing {AI}-assisted Claim Prioritization for Human Fact-checkers},
  author    = {Liu, Houjiang and Gwizdka, Jacek and Lease, Matthew},
  journal   = {Proceedings of the ACM on Human-Computer Interaction},
  volume    = {9},
  number    = {7},
  pages     = {1--49},
  year      = {2025},
  month     = oct,
  publisher = {Association for Computing Machinery},
  doi       = {10.1145/3757473},
  url       = {https://doi.org/10.1145/3757473}
}
```
