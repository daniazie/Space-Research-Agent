from smolagents import PlanningStep
import streamlit as st
from streamlit_funcs.stream import stream_text
from threading import Event, Thread

def display_plan():
        """Display the plan in a formatted way."""
        st.markdown("### Agent Plan")
        st.write_stream(stream_text(st.session_state.current_plan))

def get_choice():
    st.session_state.awaiting_plan_approval = False

    if st.session_state.get('modify') == False:
        st.session_state.awaiting_modification = False
        st.session_state.planning_status = False
        if st.session_state.get('approve') == True:
            st.write_stream(stream_text('Continuing with original plan...'))

def modify_plan():
    st.session_state.current_plan = st.session_state.modified_plan
    st.session_state.awaiting_modification = False
    st.write_stream(stream_text('Continuing with modified plan...'))

def hitl(original_plan):
    if 'planning_status' not in st.session_state:
        st.session_state.planning_status = True
        st.session_state.current_plan = original_plan
        st.session_state.awaiting_plan_approval = True
        st.session_state.awaiting_modification = True

    if st.session_state.planning_status == True:
        with st.form('get_approval'):
            display_plan()
            st.write_stream(stream_text('Approve current plan?'))
            left, middle, right = st.columns(3)    
            left.form_submit_button('Approve', on_click=get_choice, key='approve')
            middle.form_submit_button('Modify', on_click=get_choice, key='modify')
            right.form_submit_button('Cancel', on_click=get_choice, key='cancel')

        if st.session_state.cancel == True:
            return 'cancel'

        if st.session_state.awaiting_modification:
            with st.form("modify_plan"):  
                st.write_stream(stream_text('Enter your modifications:'))       
                st.text_input("Modified plan: ", value=st.session_state.current_plan, key='modified_plan')
                st.form_submit_button("Enter", on_click=modify_plan)

    new_plan = st.session_state.current_plan
    st.session_state.planning_status = False
    return new_plan
