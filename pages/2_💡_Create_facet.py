import streamlit as st
import pandas as pd
import numpy as np
import string
import time
import random
import joblib
from sentence_transformers import SentenceTransformer, util
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import AuthenticationError, NotFoundError, PermissionDeniedError
from prompt_template import Template, get_client, get_model, require_api_key, yes_probability
import datetime
import json
from page_title import page_title


# page config
st.set_page_config(layout="wide", initial_sidebar_state="expanded")
page_title('Create and add new criterion')
st.markdown("""
    <style>
    button.css-nqowgj.e1ewe7hr3{
        display: none;
    }
    ::-webkit-scrollbar {
        width: 10px;
    }
    ::-webkit-scrollbar-track {
        background: #f1f1f1;
    }
    ::-webkit-scrollbar-thumb {
        background: #888;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #555;
    }
    # .css-lrlib {
    #     padding-top: 3rem;
    # }
    </style>
""", unsafe_allow_html=True)

# data and model cache
@st.cache_data()
def load_data(url):
    data = pd.read_csv(url)
    data['similarity_numeric'] = 0
    return data

@st.cache_resource()
def load_sentenceBert():
    return SentenceTransformer('all-MiniLM-L6-v2')

@st.cache_resource()
def load_embedding():
    # path = Path(__file__).parents
    embedding_model = load_sentenceBert()
    corpus_embedding = embedding_model.encode(list(init_data['tweet_text']))
    return corpus_embedding

# functions
def similarity_search(query, data):
    search_model = load_sentenceBert()
    query_embedding = search_model.encode(query, convert_to_tensor=True)
    corpus_embedding = load_embedding()
    top_k = util.semantic_search(query_embedding, corpus_embedding, top_k=len(data))
    top_id = [i['corpus_id'] for i in top_k[0]]
    new_id = []
    for i in top_id:
        if i in list(data.index): 
            new_id.append(i)
    data = init_data.iloc[new_id]
    return data

def boolean_search(query, data):
    data = data[data['tweet_text'].str.contains(query) == True]
    return data

def generate_random(data):
    random_list = []
    for i in range(0,len(data)):
        random_list.append(round(random.uniform(0.0, 1.0), 3))
    return random_list

def generate_random_boolean(data):
    random_list = []
    for i in range(0,len(data)):
        # random_list.append(random.choice([0, 1]))
        random_list.append(1)
    return random_list

def save_processing_state():
    if 'facet_info' in st.session_state and 'temp_results' in st.session_state:
        processing_state = {
            'facet_info': st.session_state['facet_info'],
            'temp_results': st.session_state['temp_results'],
            'gpt_processing': st.session_state['gpt_processing']
        }
        # Save to session state as JSON string
        st.session_state['processing_state_json'] = json.dumps(processing_state)

def load_processing_state():
    if 'processing_state_json' in st.session_state and st.session_state['processing_state_json']:
        try:
            processing_state = json.loads(st.session_state['processing_state_json'])
            st.session_state['facet_info'] = processing_state['facet_info']
            st.session_state['temp_results'] = processing_state['temp_results']
            st.session_state['gpt_processing'] = processing_state['gpt_processing']
            return True
        except Exception as e:
            st.error(f"Error loading processing state: {str(e)}")
    return False

# initiate session state
if 'select_search' not in st.session_state:
    st.session_state.before_example = []
    st.session_state.middle_example = []
    st.session_state.after_example = []

if 'user_defined_facet_number' not in st.session_state:
    st.session_state['logger'] = []
    st.session_state['user_defined_facet'] = []
    st.session_state['user_defined_prompts'] = []
    st.session_state['user_defined_facet_number'] = 0
    st.session_state['GPT_filtered_data'] = pd.DataFrame([])
    st.session_state['search_type'] = ['none']
    st.session_state['search_query'] = ['none']
    st.session_state['number_search'] = 0
    st.session_state['number_slider_change'] = 0
    st.session_state['number_new_slider_change'] = 0
    st.session_state['number_similiarity_slider_change'] = 0
    st.session_state['start_time'] = datetime.datetime.now().timestamp()
    st.session_state['end_time'] = 0
    st.session_state['claim_candidate'] = []
    st.session_state['time_series'] = [{'start': datetime.datetime.now().timestamp()}]
    st.session_state.selected_claims = []
    st.session_state.value_watcher = [0,0,0,0]
    st.session_state.query_similarity = 0
    st.session_state.similarity_weight_boolean = True
    st.session_state['gpt_processing'] = False
    st.session_state['temp_results'] = []
    st.session_state['facet_info'] = None
    st.session_state['processing_state_json'] = None
    
# opening Your selection first leaves these unset
for key, value in {'gpt_processing': False, 'temp_results': [], 'facet_info': None, 'processing_state_json': None}.items():
    if key not in st.session_state:
        st.session_state[key] = value

# load data
TEST_URL = './final_test_data.csv'
original_data = load_data(TEST_URL)
if st.session_state['GPT_filtered_data'].empty:
    init_data = original_data
else:
    init_data = st.session_state['GPT_filtered_data'].sort_index()

df = init_data

# UI
require_api_key()

PARALLEL_REQUESTS = 4
MAX_FAILURES = 20  # pause instead of working through every claim when the service is down

def start_criterion():
    """Start scoring the criterion typed into the form."""
    name = st.session_state['new_criterion_name'].strip()
    description = st.session_state['new_criterion_description'].strip()
    if not name or not description:
        st.session_state['form_error'] = True
        return
    if name in [item['facet_name'] for item in st.session_state['user_defined_facet']]:
        name = name + "_new"
    st.session_state['time_series'].append({'GPT_start': datetime.datetime.now().timestamp()})
    st.session_state['user_defined_prompts'].append({'prompt': description})
    st.session_state['facet_info'] = {'facet_name': name, 'description': description, 'examples': []}
    # one slot per claim, so a failed request can never shift the scores of other claims
    st.session_state['temp_results'] = [None] * len(df)
    st.session_state['gpt_processing'] = True
    st.session_state['gpt_paused'] = None
    save_processing_state()

def pause_processing():
    st.session_state['gpt_paused'] = 'Paused.'

def resume_processing():
    st.session_state['gpt_paused'] = None

def end_processing():
    st.session_state['gpt_processing'] = False
    st.session_state['gpt_paused'] = None
    st.session_state['temp_results'] = []
    st.session_state['facet_info'] = None
    st.session_state['processing_state_json'] = None

def add_criterion():
    """Add the finished criterion to the data and to the filters on the Select claims page."""
    name = st.session_state['facet_info']['facet_name']
    scores = st.session_state['temp_results']
    df_copy = df.copy()
    # 0 marks a claim that could not be scored: it is not filtered in and adds nothing to the ranking
    df_copy[name] = [0 if score is None else 1 for score in scores]
    df_copy[name + '_prob'] = [0.0 if score is None else score for score in scores]
    st.session_state['GPT_filtered_data'] = df_copy
    st.session_state['user_defined_facet'].append({'facet_name': name})
    st.session_state['user_defined_facet_number'] += 1
    st.session_state['time_series'].append({'GPT_end': datetime.datetime.now().timestamp()})
    st.session_state['criterion_added'] = (name, scores.count(None))
    end_processing()

def score_claims(progress_bar):
    """Score every claim that has no score yet. Return a message if some could not be scored."""
    scores = st.session_state['temp_results']
    facet_info = st.session_state['facet_info']
    client, model = get_client(), get_model()
    texts = list(df['tweet_text'])
    failures = 0

    def show_progress():
        done = len(scores) - scores.count(None)
        progress_bar.progress(done / len(scores), text=f'Scored {done} of {len(scores)} claims')

    show_progress()
    executor = ThreadPoolExecutor(PARALLEL_REQUESTS)
    try:
        futures = {}
        for i, score in enumerate(scores):
            if score is None:
                prompt = Template(facet_info['facet_name'], texts[i], facet_info['description'], facet_info['examples']).prompt()
                futures[executor.submit(yes_probability, client, model, prompt)] = i
        for future in as_completed(futures):
            try:
                scores[futures[future]] = future.result()
                save_processing_state()
            except (AuthenticationError, PermissionDeniedError):
                return 'The AI service rejected the API key.'
            except NotFoundError:
                return f'The AI service has no model called {model}.'
            except Exception as e:
                failures += 1
                if failures >= MAX_FAILURES:
                    return f'Too many requests failed. Last error: {e}'
            show_progress()
    finally:
        # also runs when the user pauses, cancels or leaves the page
        executor.shutdown(wait=False, cancel_futures=True)
    if failures:
        return f"{failures} claim{'s' if failures != 1 else ''} could not be scored."
    return None

# Check if we need to resume processing
load_processing_state()

if st.session_state['gpt_processing']:
    st.info(f"Creating criterion: **{st.session_state['facet_info']['facet_name']}**")
    progress_bar = st.empty()
    controls = st.empty()

    if not st.session_state.get('gpt_paused'):
        with controls.container(horizontal=True):
            st.button('Pause', on_click=pause_processing)
            st.button('Cancel', on_click=end_processing)
        st.caption('If you leave this page, scoring stops and continues when you come back.')
        problem = score_claims(progress_bar)
        if problem is None:
            add_criterion()
        else:
            st.session_state['gpt_paused'] = problem
        st.rerun()

    # paused by the user or by a problem: keep the scores so far and let the user decide
    scores = st.session_state['temp_results']
    done = len(scores) - scores.count(None)
    progress_bar.progress(done / len(scores), text=f'Scored {done} of {len(scores)} claims')
    st.warning(st.session_state['gpt_paused'])
    with controls.container(horizontal=True):
        st.button('Continue', type='primary', on_click=resume_processing)
        if done:
            st.button(f'Finish without the other {scores.count(None)}', on_click=add_criterion)
        st.button('Cancel', on_click=end_processing)
    
else:
    if 'criterion_added' in st.session_state:
        added_name, not_scored = st.session_state.pop('criterion_added')
        st.success(f'Added the new criterion **{added_name}**. Go to the Select claims page to use it.', icon='✅')
        if not_scored:
            st.warning(f'{not_scored} claims have no score for it and are shown as "n/a".')

    st.info(f'An AI model will score every claim against your new criterion. Please provide a **:red[detailed description]** so that it can tell which claims match.')

    def start_GPT():
        st.session_state['time_series'].append({'GPT_edit_prompt': datetime.datetime.now().timestamp()})

    col1, col2, col3 = st.columns([5,0.25,5])

    with col1:
        facet_name = st.text_input(f'**Criterion name**: what is your new criterion?',
                                        placeholder="propaganda", 
                                        key='new_criterion_name',
                                        on_change=start_GPT)
        prompts_1 = st.text_area(f'**Descriptions**: how would you describe the new criterion?',
                                        placeholder='Claims are sensationalized or contain hyperbolic language grabbing public attention, thus easily calling people to action.',
                                        height= 160,
                                        key='new_criterion_description',
                                        on_change=start_GPT)
                
    with col3:
        prompt_template = st.selectbox(
            f'**View prompt examples:**',
            ('Propaganda', 'Difficult', 'Urgent')
        )

        if prompt_template == 'Propaganda':
            with st.chat_message("user", avatar = "🧑‍💻"):
                st.write(f"I want to identify claims that are propaganda.")
            with st.chat_message("user", avatar = "🧑‍💻"):
                st.write(f"Claims are sensationalized or contain hyperbolic language grabbing public attention, thus easily calling people to action.")

        if prompt_template == 'Difficult':
            with st.chat_message("user", avatar = "🧑‍💻"):
                st.write(f"I want to identify claims that are difficult to check.")
            with st.chat_message("user", avatar = "🧑‍💻"):
                st.write(f"To fact-check this claim is very difficult because there is no evidence, it requires a long time, or it is too subjective.")

        if prompt_template == 'Urgent':
            with st.chat_message("user", avatar = "🧑‍💻"):
                st.write(f"I want to identify claims that are urgent.")
            with st.chat_message("user", avatar = "🧑‍💻"):
                st.write(f"Fact-checker should immediately fact-check this claim otherwise it might cause distrastous harm to the public.")

    st.button('Confirm and add new criterion', type='primary', on_click=start_criterion)
    if st.session_state.pop('form_error', False):
        st.error('Please complete both the name and the description of your new criterion.', icon="👻")
