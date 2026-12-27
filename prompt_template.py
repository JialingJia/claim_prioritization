import math
import os
import streamlit as st
from openai import OpenAI

# TACC's LiteLLM service. Any OpenAI-compatible service works if it returns token probabilities.
DEFAULT_BASE_URL = 'https://ai.tejas.tacc.utexas.edu/v1'
DEFAULT_MODEL = 'DeepSeek-V3.2'

def get_setting(name, default=None):
    # Streamlit secrets first, then the environment
    try:
        return st.secrets[name]
    except (KeyError, FileNotFoundError):
        return os.environ.get(name, default)

def get_api_key():
    return get_setting('LITELLM_API_KEY')

def get_model():
    return get_setting('LITELLM_MODEL', DEFAULT_MODEL)

@st.cache_resource()
def make_client(api_key, base_url):
    # failed requests are retried 4 times with increasing waits
    return OpenAI(api_key=api_key, base_url=base_url, max_retries=4, timeout=30)

def get_client():
    return make_client(get_api_key(), get_setting('LITELLM_BASE_URL', DEFAULT_BASE_URL))

def require_api_key():
    # Stop with a readable message instead of failing on every request
    if not get_api_key():
        st.error('Custom criteria are unavailable: no TACC API key (LITELLM_API_KEY) is configured for this site.')
        st.stop()

class Template:
    def __init__ (self, facet, input, description, example):
        self.facet = facet
        self.input = input
        self.description = description
        self.example = example

    def des_context(self):
        context = """\n###\nContext:""" + self.description
        return context

    def ex_context(self):
        context = ""
        for idx, example in enumerate(self.example):
            if example[1] == 1:
                context_example = """\n###\nInput: """ + example[0] + """\n###\nOutput: yes"""
            if example[1] == 0:
                context_example = """\n###\nInput: """ + example[0] + """\n###\nOutput: no"""
            context = context_example
        return context

    def prompt(self):
        intro = """\n###\nInput:""" + self.input
        user_defined_instruct = """\n###\nIdentify whether the input claim is """ + f"""{self.facet}""" + """ and output yes or no."""
        output = """\n###\nOutput:"""
        if self.description and self.example:
            context = self.des_context() + self.ex_context()
        elif self.description:
            context = self.des_context()
        elif self.example:
            context = self.ex_context()
        else:
            context = ""

        prompt = user_defined_instruct + context + intro + output
        return prompt 
    
def yes_probability(client, model, prompt):
    """Return the probability (0-1) that the model answers "yes" to the prompt.

    Raises an error if the model gives no usable answer, so that a missing score is never made up.
    """
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a helpful assistant that responds with only 'yes' or 'no'."},
            {"role": "user", "content": prompt}
        ],
        max_tokens=10,
        temperature=0,
        logprobs=True,
        top_logprobs=5
    )
    logprobs = response.choices[0].logprobs
    if not logprobs or not logprobs.content:
        raise ValueError(f'{model} returned no token probabilities')

    # "yes", "Yes" and " yes" are separate tokens, so add up all spellings of each answer
    yes_prob = no_prob = 0
    for item in logprobs.content[0].top_logprobs:
        answer = item.token.strip().lower()
        if answer == 'yes':
            yes_prob += math.exp(item.logprob)
        elif answer == 'no':
            no_prob += math.exp(item.logprob)
    if yes_prob + no_prob == 0:
        raise ValueError(f'{model} did not answer yes or no')
    return round(yes_prob / (yes_prob + no_prob), 3)
