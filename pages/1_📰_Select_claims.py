import streamlit as st
import pandas as pd
import numpy as np
import json
import html
import re
from pathlib import Path
import joblib
from sentence_transformers import SentenceTransformer, util
import streamlit.components.v1 as componentsvalue_watcher
import plotly.figure_factory as ff
import requests
import datetime
import base64
from PIL import Image
import time
from page_title import page_title

######## page config ########

st.set_page_config(layout="wide")
page_title('Select claims')
## modify interface lookup
st.markdown("""
    <style>
    # div.mantine-Group-root.mantine-1qj7haw{
    #     gap: 0rem;
    # }
    button.css-nqowgj.e1ewe7hr3{
        display: none;
    }
    ::-webkit-scrollbar {
        width: 5px;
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
    # .css-1oe5cao {
    #     padding-top: 3rem;
    # }
    [data-testid=stVerticalBlock]{
        gap: 0.5rem;
    }
    .css-1629p8f h4 {
        font-weight: 300;
    }
    # label.st-bl {
    #     padding-top: 9px;
    #     padding-right: 0px;
    # }
    # label.st-d5 {
    #     padding-top: 9px;
    #     padding-right: 0px;
    # }
    # label.st-e2 {
    #     padding-top: 9px;
    #     padding-right: 0px;
    # }
    button[title="View fullscreen"]{
        visibility: hidden;
    }
    /* hover preview: fit the whole post above or below its button */
    [data-testid="stTooltipContent"]:has(img) {
        max-height: none;
    }
    [data-testid="stTooltipContent"] img {
        max-width: min(400px, 80vw);
        max-height: 42vh;
    }
    div.css-1dx1gwv {
        visibility: hidden;
        padding-top: 0px;
    }
    </style>
    """,unsafe_allow_html=True)

######## data and model cache ########
@st.cache_data()
def load_data(url):
    data = pd.read_csv(url)
    data['similarity_numeric'] = 0
    return data

@st.cache_data(show_spinner=False)
def filter_data(data, facet):
    data = data.loc[(data[facet] == 1)]
    data = data.sort_values(by='weighted_score', ascending=False)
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

## session state
if 'user_defined_facet_number' not in st.session_state:
    st.session_state['logger'] = []
    st.session_state['user_defined_facet'] = []
    st.session_state['user_defined_prompts'] = []
    st.session_state['user_defined_facet_number'] = 0
    st.session_state['GPT_filtered_data'] = pd.DataFrame([])
    # old log variables
    st.session_state['search_type'] = ['none']
    st.session_state['search_query'] = [{'type':'none', 'query':'none'}]
    # new log variables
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

# claims ticked on any page of results but not saved yet: {tweet_id: row}
if 'picked_claims' not in st.session_state:
    st.session_state['picked_claims'] = {}

if 'gpt_processing' not in st.session_state:
    st.session_state['gpt_processing'] = False

if 'temp_results' not in st.session_state:
    st.session_state['temp_results'] = []
    
if 'facet_info' not in st.session_state:
    st.session_state['facet_info'] = None
    
if 'processing_state_json' not in st.session_state:
    st.session_state['processing_state_json'] = None

## detect feature changes
def increment_predefined_counter():
    st.session_state['number_slider_change'] += 1
    st.session_state['time_series'].append({'slider': datetime.datetime.now().timestamp()})

def increment_similarity_counter():
    st.session_state['number_similiarity_slider_change'] += 1
    st.session_state['time_series'].append({'similarity_slider': datetime.datetime.now().timestamp()})

def increment_customized_counter():
    st.session_state['number_new_slider_change'] += 1
    st.session_state['time_series'].append({'customized_slider': datetime.datetime.now().timestamp()})

def increment_search_counter():
    st.session_state['number_search'] += 1 
    # st.session_state['search_content'].append({'type': query_search ,'query': query})
    st.session_state['time_series'].append({'search': datetime.datetime.now().timestamp()})

## initiate feature state
st.session_state.verifiable = True
st.session_state.false_info = True
st.session_state.interest_to_public = True
st.session_state.general_harm = True
# initiate customized facet
if st.session_state['user_defined_facet']:
    for item in st.session_state['user_defined_facet']:
        new_facet = item['facet_name']
        st.session_state[new_facet] = True

## functions
def similarity_search(query, data):
    # st.dataframe(data)
    search_model = load_sentenceBert()
    query_embedding = search_model.encode(query, convert_to_tensor=True)
    corpus_embedding = load_embedding()
    top_k = util.semantic_search(query_embedding, corpus_embedding, top_k=len(init_data))
    top_id = [i['corpus_id'] for i in top_k[0]]
    sim_score = {}
    for idx, item in zip(top_id, [i['score'] for i in top_k[0]]):
        sim_score[idx] = item
    new_id = []
    for i in top_id:
        if i in list(data.index): 
            new_id.append(i)
    data = init_data.iloc[new_id]
    data['similarity_numeric'] = [sim_score[i] for i in new_id]
    data['weighted_score'] = data['weighted_score'] + data['similarity_numeric']*0.5
    # st.write(data)
    data = data.sort_values(by='weighted_score', ascending=False)
    # st.write(data)
    return data

def boolean_search(query, data):
    data = data[data['tweet_text'].str.contains(query) == True]
    return data

def draw_graph(data, name, prob):
    df_fig = data[data[name] == 1]
    fig = ff.create_distplot([df_fig[prob]*10], group_labels=['x'], bin_size=.1, show_rug=False, show_curve=False, colors=['rgba(255, 75, 75, 0.65)'])
    fig.update_layout(showlegend=False, height=50, margin=dict(l=0, r=0, t=0, b=0))
    fig.update_layout(yaxis={'visible': False, 'showticklabels': False}, xaxis={'visible': False, 'showticklabels': False})
    if name + '_slider' in st.session_state:
        fig.add_vrect(x0=st.session_state[name + '_slider'][0]*10, x1=st.session_state[name + '_slider'][1]*10,fillcolor="rgba(255, 75, 75, 0.35)", opacity=0.5,layer="below", line_width=1.5, line_color="rgba(255, 75, 75, 0.7)")
    else:
        fig.add_vrect(x0=0.0, x1=10.0,fillcolor="rgba(255, 75, 75, 0.35)", opacity=0.5,layer="below", line_width=1.5, line_color="rgba(255, 75, 75, 0.7)")
    graph = st.plotly_chart(fig, theme='streamlit', config={'staticPlot': True}, width='stretch')
    return graph

def re_rank(data):
    data['weighted_score'] = (data['verifiable']*np.square(data['verifiable_numeric']*verifiable_weight_slider)
                                        + data['false_info']*np.square(data['false_info_numeric']*false_info_weight_slider)
                                        + data['interest_to_public']*np.square(data['interest_to_public_numeric']*interest_to_public_weight_slider)
                                        + data['general_harm']*np.square(data['general_harm_numeric']*general_harm_weight_slider))
    if st.session_state['user_defined_facet']:
        for item in st.session_state['user_defined_facet']:
            new_facet = item['facet_name']
            # new_facet_weight = new_facet + '_weight_slider'
            data['weighted_score'] = data['weighted_score'] + np.square(data[new_facet]*data[new_facet + "_prob"]*st.session_state[new_facet + '_weight_slider'])
    if data['similarity_numeric'].empty != True:
        data['weighted_score'] = data['weighted_score'] + np.square(data['similarity_numeric']*similarity_weight_slider)
    if sum(data['weighted_score']) != 0:
        data = data.sort_values(by='weighted_score', ascending=False)
    else:
        data = data.sort_index()
    return data
        
def clear_picks():
    st.session_state['picked_claims'] = {}

def save_picks():
    st.session_state['claims_to_save'] = pd.DataFrame(list(st.session_state['picked_claims'].values()))
    clear_picks()

def toggle_pick(row):
    if st.session_state['pick_' + row['tweet_id']]:
        st.session_state['picked_claims'][row['tweet_id']] = row
    else:
        st.session_state['picked_claims'].pop(row['tweet_id'], None)

def claim_text(text):
    # tweets are plain text: decode &amp; and the like, and stop $, * or _ acting as markdown
    return re.sub(r'([\\`*_\[\]<~$]|:(?=[\w/]+:))', r'\\\1', html.unescape(text))

def score_text(claim, column):
    # custom criteria mark claims that the AI could not score with 0 in the column without _prob
    if column.endswith('_prob') and claim[column.removesuffix('_prob')] == 0:
        return 'n/a'
    return f'{claim[column]:.2f}'

def claim_label(text, query):
    # show the claim with the searched words highlighted
    words = [re.escape(word) for word in query.split()]
    if not words:
        return claim_text(text)
    parts = re.split('(' + '|'.join(words) + ')', html.unescape(text), flags=re.IGNORECASE)
    return ''.join(f':red[**{claim_text(part)}**]' if i % 2 else claim_text(part) for i, part in enumerate(parts))

@st.dialog('Original post')
def preview_claim(row):
    st.image(IMAGE_URL.format(row['tweet_id']), width='stretch')
    st.caption('Archived screenshot. A few screenshots show a different post, so compare it with the claim:')
    st.markdown(claim_text(row['tweet_text']))

def reset_custom_facet():
    # drop the kept slider/switch values so a later criterion with the same name starts fresh
    for item in st.session_state['user_defined_facet']:
        for suffix in ('_check', '_select', '_weight_slider', '_slider'):
            st.session_state.pop(item['facet_name'] + suffix, None)
    del st.session_state['user_defined_facet']
    del st.session_state['user_defined_prompts']
    del st.session_state['user_defined_facet_number']
    del st.session_state['GPT_filtered_data']

## load data
TEST_URL = './final_test_data.csv'
IMAGE_URL = 'https://raw.githubusercontent.com/JialingJia/houjiang-website/master/research_data/checkworthy_tweet/img/{}.png'
original_data = load_data(TEST_URL)
if st.session_state['GPT_filtered_data'].empty:
    init_data = original_data
else:
    init_data = st.session_state['GPT_filtered_data'].sort_index()

df_filter_data = init_data
df_filter_data['search'] = ''
df_filter_data['topics'] = ''
df_filter_data['preview'] = 'tweet'

# Check for in-progress facet creation
if 'gpt_processing' in st.session_state and st.session_state['gpt_processing']:
    st.warning("⚠️ A new criterion is currently being processed in the 'Create facet' page.")
    st.info("Please complete the processing or cancel it before using this page to avoid errors.")
    
    # # Provide button to navigate to create facet page
    # if st.button("Go to Create Facet Page"):
    #     # Use query parameters to navigate
    #     st.query_params["page"] = "create_facet"
    #     st.rerun()
    
    # Provide button to cancel processing (emergency override)
    if st.button("Emergency Cancel Processing", type="secondary", help="Use this only if processing is stuck"):
        st.session_state['gpt_processing'] = False
        st.session_state['temp_results'] = []
        st.session_state['facet_info'] = None
        st.session_state['processing_state_json'] = None
        st.rerun()
    
    # Exit early - don't try to render the rest of the page
    st.stop()

# Safely check if custom facets exist in the dataframe
if st.session_state['user_defined_facet']:
    for item in st.session_state['user_defined_facet']:
        new_facet = item['facet_name']
        # Check if the column exists before trying to use it
        if new_facet not in df_filter_data.columns:
            # Initialize with default values if the column doesn't exist
            df_filter_data[new_facet] = 0
            df_filter_data[new_facet + '_prob'] = 0.0

######## interface layout ########

## search input
query_search = 'similarity'
query = st.text_input("search:", label_visibility="collapsed", placeholder="Search claims", key='claim_query', persist_state='session', on_change=increment_search_counter, width="stretch")

## sidebar
with st.sidebar:

    # if query_search == 'Similarity Search' and query:
    if query:
        # st.markdown("""<hr style="margin:1em 0px" /> """, unsafe_allow_html=True)
        st.markdown('## Query similarity')
        similarity_weight_slider = st.slider('Query similarity weight', key='query_similarity_weight', persist_state='session', min_value=0.0, value=0.5, max_value=1.0, format="%f", label_visibility='hidden', on_change=increment_similarity_counter)
        df_filter_data = similarity_search(query, df_filter_data)
        df_filter_data['search'] = query
        st.markdown("""<hr style="margin:1em 0px" /> """, unsafe_allow_html=True)
    else:
        similarity_weight_slider = 0

    st.markdown('## Preset')

    col1, col2 = st.columns([6, 1])
    with col1:
        verifiable = st.checkbox('Verifiable', key='verifiable_on', persist_state='session', help="The system helps you rank tweets that are likely to be verifiable at the top.", value=True, on_change=increment_predefined_counter)
    with col2:
        if verifiable:
            verifiable_select = st.toggle('.', key='verifiable_select', persist_state='session', label_visibility='hidden')
    if verifiable:
        verifiable_weight_slider = st.slider('verifiable', key='verifiable_weight', persist_state='session', min_value=0.0, value=0.1, max_value=1.0, format="%f", label_visibility='collapsed', on_change=increment_predefined_counter)
        if verifiable_select:
            st.session_state.verifiable = False
            draw_graph(df_filter_data, 'verifiable', 'verifiable_numeric')
            if verifiable_weight_slider == 0.00:
                st.session_state.verifiable = True
            verifiable_slider = st.slider('Select a range of values',0.00, 1.00, (0.00, 1.00), format="%f",
                                        key='verifiable_slider', persist_state='session', disabled=st.session_state.verifiable, label_visibility='collapsed', on_change=increment_predefined_counter)
    else:
        verifiable_weight_slider = 0
        
    # st.markdown("""<hr style="margin:1em 0px" /> """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([6, 1])
    with col1:
        false_info = st.checkbox('Likely to be false', key='false_info_on', persist_state='session', help="The system helps you rank tweets that are likely to contain false information at the top.", value=True, on_change=increment_predefined_counter)
    with col2:
        if false_info:
            false_info_select = st.toggle('.', key='false_info_select', persist_state='session', label_visibility='hidden')
    if false_info:
        false_info_weight_slider = st.slider('false_info', key='false_info_weight', persist_state='session', min_value=0.0, value=0.1, max_value=1.0, format="%f", label_visibility='collapsed', on_change=increment_predefined_counter)
        if false_info_select:
            st.session_state.false_info = False
            draw_graph(df_filter_data, 'false_info', 'false_info_numeric')
            if false_info_weight_slider == 0.00:
                st.session_state.false_info = True
            false_info_slider = st.slider('Select a range of values',0.0, 1.0, (0.0, 1.0), format="%f",
                                        key='false_info_slider', persist_state='session', disabled=st.session_state.false_info, label_visibility='collapsed', on_change=increment_predefined_counter)
    else:
        false_info_weight_slider = 0
    
    # st.markdown("""<hr style="margin:1em 0px" /> """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([6, 1])
    with col1:
        general_harm = st.checkbox('Likely to cause harm', key='general_harm_on', persist_state='session', help="The system helps you rank claims that are likely to cause harm to the society at the top.", value=True, on_change=increment_predefined_counter)
    with col2:
        if general_harm:
            general_harm_select = st.toggle('.', key='general_harm_select', persist_state='session', label_visibility='hidden')
    if general_harm:
        general_harm_weight_slider = st.slider('general_harm', key='general_harm_weight', persist_state='session', min_value=0.0, value=0.1, max_value=1.0, format="%f", label_visibility='collapsed', on_change=increment_predefined_counter)
        if general_harm_select:
            st.session_state.general_harm = False
            if general_harm_weight_slider == 0.00:
                st.session_state.general_harm = True
            draw_graph(df_filter_data, 'general_harm', 'general_harm_numeric')
            general_harm_slider = st.slider('Select a range of values',0.0, 1.0, (0.0, 1.0), format="%f",
                                        key='general_harm_slider', persist_state='session', disabled=st.session_state.general_harm, label_visibility='collapsed', on_change=increment_predefined_counter)
    else:
        general_harm_weight_slider = 0
        
    # st.markdown("""<hr style="margin:1em 0px" /> """, unsafe_allow_html=True)

    col1, col2 = st.columns([6, 1])
    with col1:
        public_interest = st.checkbox('Interest to the public', key='interest_to_public_on', persist_state='session', help="The system helps you rank claims that the public might be more interested in at the top.", value=True, on_change=increment_predefined_counter)
    with col2:
        if public_interest:
            interest_to_public_select = st.toggle('.', key='interest_to_public_select', persist_state='session', label_visibility='hidden')
    if public_interest:
        interest_to_public_weight_slider = st.slider('interest_to_public', key='interest_to_public_weight', persist_state='session', min_value=0.0, value=0.1, max_value=1.0, format="%f", label_visibility='collapsed', on_change=increment_predefined_counter)
        if interest_to_public_select:
            st.session_state.interest_to_public = False
            if interest_to_public_weight_slider == 0.00:
                st.session_state.interest_to_public = True
            draw_graph(df_filter_data, 'interest_to_public', 'interest_to_public_numeric')
            interest_to_public_slider = st.slider('Select a range of values',0.0, 1.0, (0.0, 1.0), format="%f",
                                        key='interest_to_public_slider', persist_state='session', disabled=st.session_state.interest_to_public, label_visibility='collapsed', on_change=increment_predefined_counter)
    else:
        interest_to_public_weight_slider = 0 
        
    # st.markdown("""<hr style="margin:1em 0px" /> """, unsafe_allow_html=True)
    
    weight_slider_list = [verifiable_weight_slider, false_info_weight_slider, general_harm_weight_slider, interest_to_public_weight_slider]
    criteria_list = ['verifiable', 'false_info', 'general_harm', 'interest_to_public']

    st.markdown("""<hr style="margin:1em 0px" /> """, unsafe_allow_html=True)
    st.markdown('## Customized')

    if st.session_state['user_defined_facet']:
        st.session_state.reset = False
        for item in st.session_state['user_defined_facet']:
            new_facet = item['facet_name']
            new_facet_slider = new_facet + '_slider'
            new_facet_check = new_facet + '_check'
            col1, col2 = st.columns([6, 1])
            with col1:
                new_facet_check = st.checkbox("""{new_facet}""".format(new_facet=item['facet_name'].capitalize()), key=new_facet + '_check', persist_state='session', value=True, on_change=increment_customized_counter)
            with col2:
                if new_facet_check:
                    new_facet_select = st.toggle('.', key=new_facet + '_select', persist_state='session', label_visibility='hidden')
            # st.write(st.session_state[new_facet + '_check'])
            if st.session_state[new_facet + '_check']:
                new_facet_weight_slider = st.slider('xx', key=new_facet + '_weight_slider', persist_state='session', min_value=0.0, value=0.1, max_value=1.0, format="%f", label_visibility='collapsed', on_change=increment_customized_counter)
                # st.write(new_facet_weight_slider)
                weight_slider_list.append(st.session_state[new_facet + '_weight_slider'])
                criteria_list.append(new_facet)
                if new_facet_select:
                    st.session_state[new_facet] = False
                    if new_facet_weight_slider == 0.00:
                        st.session_state[new_facet] = True
                    draw_graph(df_filter_data, new_facet, new_facet + "_prob")
                    new_facet_slider = st.slider('Select a range of values',0.0, 1.0, (0.0, 1.0), format="%f",
                                            key=new_facet_slider, persist_state='session', disabled=st.session_state[new_facet], label_visibility='collapsed', on_change=increment_customized_counter)
            else:
                # new_facet_weight_slider = new_facet + '_weight_slider'
                st.session_state[new_facet + '_weight_slider'] = 0
    else:
        st.session_state.reset = True

    st.markdown("""<br> """, unsafe_allow_html=True)

    reset = st.button('reset customized facet', type="secondary", disabled=st.session_state.reset)

## search results

# filter data
df_filter_data = re_rank(df_filter_data)
if verifiable:
    if verifiable_select:
        df_filter_data = filter_data(df_filter_data, 'verifiable')
        df_filter_data = df_filter_data[df_filter_data['verifiable_numeric'].between(st.session_state['verifiable_slider'][0], st.session_state['verifiable_slider'][1])]

if false_info:    
    if false_info_select:
        df_filter_data = filter_data(df_filter_data, 'false_info')
        df_filter_data = df_filter_data[df_filter_data['false_info_numeric'].between(st.session_state['false_info_slider'][0], st.session_state['false_info_slider'][1])]

if public_interest:
    if interest_to_public_select:
        df_filter_data = filter_data(df_filter_data, 'interest_to_public')
        df_filter_data = df_filter_data[df_filter_data['interest_to_public_numeric'].between(st.session_state['interest_to_public_slider'][0], st.session_state['interest_to_public_slider'][1])]

if general_harm:
    if general_harm_select:
        df_filter_data = filter_data(df_filter_data, 'general_harm')
        df_filter_data = df_filter_data[df_filter_data['general_harm_numeric'].between(st.session_state['general_harm_slider'][0], st.session_state['general_harm_slider'][1])]

if st.session_state['user_defined_facet']:
    for item in st.session_state['user_defined_facet']:
        new_facet = item['facet_name']
        new_slider = new_facet + '_slider'
        if st.session_state[new_facet + '_check']:
            if st.session_state[new_facet + '_select']:
                df_filter_data = filter_data(df_filter_data, new_facet)
                df_filter_data = df_filter_data[df_filter_data[new_facet + '_prob'].between(st.session_state[new_slider][0], st.session_state[new_slider][1])]

## re-rank data based on user interactions

for ele1, ele2 in zip(weight_slider_list, st.session_state.value_watcher):
    if ele1 != ele2:
        df_filter_data = re_rank(df_filter_data)

## pagination
batch_size = 20
total_claims = len(df_filter_data)
num_pages = max(1, -(-total_claims // batch_size))

# start again from the first page whenever the results or their order change
result_order = tuple(df_filter_data['tweet_id'])
if st.session_state.get('result_order') != result_order:
    st.session_state['result_order'] = result_order
    st.session_state['claims_page'] = 1

## render search results
picked = st.session_state['picked_claims']

with st.container(horizontal=True, vertical_alignment='center'):
    st.markdown(f"**{len(picked)} selected**", width='content')
    st.button('Save selection', type='primary', disabled=not picked, on_click=save_picks)
    st.button('Clear', disabled=not picked, on_click=clear_picks)

with st.container(horizontal=True, vertical_alignment='center', horizontal_alignment='distribute'):
    page_info = st.empty()
    current_page = st.pagination(num_pages, key='claims_page', persist_state='session')

first = (current_page - 1) * batch_size
df_render = df_filter_data.iloc[first:first + batch_size]
if total_claims:
    page_info.caption(f"Claims {first + 1}–{first + len(df_render)} of {total_claims}", width='content')
else:
    st.info('No claims match the current filters.')

# scores to show on each claim, in the same order as the sidebar
score_columns = {'Verifiable': 'verifiable_numeric', 'False': 'false_info_numeric', 'Harm': 'general_harm_numeric', 'Public interest': 'interest_to_public_numeric'}
for item in st.session_state['user_defined_facet']:
    score_columns[item['facet_name'].capitalize()] = item['facet_name'] + '_prob'

# a new key for each page of results makes the list start at the top
if total_claims:
    with st.container(height=720, border=False, key=f'claims_{hash(result_order)}_{current_page}'):
        for claim in df_render.to_dict('records'):
            row = {name: claim[name] for name in ['tweet_text', 'tweet_id', 'search', 'topics', 'preview']}
            row['tweet_id'] = str(row['tweet_id'])
            pick_key = 'pick_' + row['tweet_id']
            st.session_state[pick_key] = row['tweet_id'] in picked
            with st.container(border=True):
                st.checkbox(claim_label(row['tweet_text'], query), key=pick_key, on_change=toggle_pick, args=(row,))
                with st.container(horizontal=True, vertical_alignment='center', horizontal_alignment='distribute'):
                    st.caption(' · '.join(f'{claim_text(name)} **{score_text(claim, column)}**' for name, column in score_columns.items()), width='content')
                    if st.button('Preview', key='preview_' + row['tweet_id'], icon=':material/visibility:', type='tertiary',
                                 help=f"![Original post]({IMAGE_URL.format(row['tweet_id'])})"):
                        preview_claim(row)

selected_claims = st.session_state.pop('claims_to_save', [])
if len(selected_claims) > 0:
    st.session_state['time_series'].append({'selection': datetime.datetime.now().timestamp()})
    st.session_state['end_time'] = datetime.datetime.now().timestamp()
    st.session_state['time_series'].append({'end': datetime.datetime.now().timestamp(), "selected_claims": selected_claims})
    st.toast(f"{len(selected_claims)} claim{'s' if len(selected_claims) != 1 else ''} saved to Your selection.", icon="🎉")

## logger
propability_range = []
for item in criteria_list:
    try:
        propability_range.append({item:st.session_state[item + "_slider"]})
    except:
        propability_range.append({item:[0,0]})

if query and {'type':query_search, 'query':query} != st.session_state['search_query'][-1]:
    st.session_state['search_query'].append({'type':query_search, 'query':query})

logger = [
    # {'user_id': st.experimental_user.email}, 
    {'selected_claims': selected_claims}, 
    {'user_query': st.session_state['search_query']},
    {'number_query': st.session_state['number_search']}, 
    {'number_slider_change': st.session_state['number_slider_change']}, 
    {'number_similiarity_slider_change': st.session_state['number_similiarity_slider_change']},
        {'page': {
            'current_page': current_page, 
            'batch_size': batch_size, 
            # 'total_pages': total_pages
            }}, 
        {'time': {
            'start_time': st.session_state['start_time'],
            'end_time': st.session_state['end_time']
            }},
    {'criteria_list': criteria_list}, 
    {'criteria_weight': [float(w) for w in weight_slider_list]}, 
    {'criteria_probability_range': propability_range},
    {'similarity_weight': float(similarity_weight_slider)},
    {'user_prompts': st.session_state['user_defined_prompts']},
    {'number_customized_slider_change': st.session_state['number_new_slider_change']}
        ]

## update start time

st.session_state.value_watcher = weight_slider_list
st.session_state.query_similarity = similarity_weight_slider

if len(selected_claims) > 0:
    st.session_state.claim_selected = False
    st.session_state['start_time'] = st.session_state['end_time']
    st.session_state['logger'].append(logger)
    ## clear previous log
    st.session_state['search_query'] = [{'type':'none', 'query':'none'}]
    st.session_state['number_search'] = 0
    st.session_state['number_slider_change'] = 0
    st.session_state['number_new_slider_change'] = 0
    st.session_state['number_similiarity_slider_change'] = 0
else:
    st.session_state.claim_selected = True

with st.sidebar:
    if reset:
        st.error("Reset facet might delete the AI-processed data. Do you really want to do this?")
        st.button("Yes I'm ready to rumble", on_click=reset_custom_facet)
            # del st.session_state['user_defined_facet']
            # del st.session_state['user_defined_prompts']
            # del st.session_state['user_defined_facet_number']
            # del st.session_state['GPT_filtered_data']
            # st.experimental_rerun()
            # st.cache_data.clear()
            # new_facet_check.empty()
            # new_facet_select.empty()
            # new_facet_slider.empty()
            # new_facet_weight_slider.empty()
            # new_facet.empty()
            # st_autorefresh(interval=1000, key="autorefresh")

# st.write(st.session_state['user_defined_facet'])
# st.write("number_slider_change", st.session_state['number_slider_change'])
# st.write("number_similiarity_slider_change", st.session_state['number_similiarity_slider_change'])
# st.write("number_new_slider_change", st.session_state['number_new_slider_change'])
# st.write("number_search", st.session_state['number_search'])
# st.write("search_query", st.session_state['search_query'])

# st.write(logger)
# st.write(st.session_state['time_series'])