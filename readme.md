# Claim Prioritization Prototype

A tool for fact-checkers and journalists to efficiently identify and prioritize checkworthy social media claims using AI-powered criteria. 

To appear at CSCW2025: Liu, H., Gwizdka, J., & Lease, M. (2024). Exploring multidimensional checkworthiness: Designing AI-assisted claim prioritization for human fact-checkers. In arXiv [cs.HC]. arXiv. http://arxiv.org/abs/2412.08185

![Claim Prioritization Tool](claim_prioritization_UI.jpg)

## Overview

This application was developed by [the AI and Human-Centered Computing Group](https://ai.ischool.utexas.edu/) at the University of Texas at Austin. It explores how fact-checkers and journalists can use different claim criteria to prioritize checkworthy content for fact-checking.

The prototype uses three AI models to analyze, rank, and filter hundreds or thousands of social media claims based on various criteria, including verifiability, potential falsehood, public interest, and potential for harm.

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

To use custom criteria, store your key for TACC's LiteLLM service in `.streamlit/secrets.toml` (git-ignored). Everything else works without a key.

```toml
LITELLM_API_KEY = "your-key"
```

Two optional lines change the defaults. The model must return token probabilities (`logprobs`), and scores from different models are not comparable.

```toml
LITELLM_MODEL = "DeepSeek-V3.2"
LITELLM_BASE_URL = "https://ai.tejas.tacc.utexas.edu/v1"
```

## Deploying the live site

The app runs on [Streamlit Community Cloud](https://share.streamlit.io):

1. Sign in with GitHub and choose **Create app**.
2. Select this repository, the `main` branch, and `👋Introduction.py` as the main file.
3. Under **Advanced settings**, choose Python 3.12. To enable custom criteria, paste the `LITELLM_API_KEY` line above into **Secrets**.
4. Choose **Deploy**. Later pushes to `main` redeploy the site automatically.

Each custom criterion sends about 520 requests to TACC on your key, and anyone with the link can create one. Check that your TACC allocation allows a public site.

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

```
@ARTICLE{Houjiang2024-sm,
  title         = "Exploring Multidimensional Checkworthiness: Designing
                   {AI}-assisted Claim Prioritization for Human Fact-checkers",
  author        = "Liu, Houjiang and Gwizdka, Jacek and Lease, Matthew",
  journal       = "arXiv [cs.HC]",
  month         =  dec,
  year          =  2024,
  archivePrefix = "arXiv",
  primaryClass  = "cs.HC",
  arxivid        = "2412.08185",
  note          = "To appear at CSCW 2025"
}
```