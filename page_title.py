import streamlit as st

def page_title(text):
    """Show the page title level with the first link in the left panel.

    Call it right after st.set_page_config, so that nothing sits above the title.
    """
    st.html('''
        <style>
        [data-testid="stMainBlockContainer"] {
            padding-top: 4.55rem;
        }
        [data-testid="stMainBlockContainer"] h1 {
            font-size: 2rem;
            line-height: 1.2;
            padding-top: 0;
        }
        </style>
    ''')
    st.title(text)
