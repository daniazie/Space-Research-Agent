# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.18.1
#   kernelspec:
#     display_name: space
#     language: python
#     name: python3
# ---

# %%
from smolagents import CodeAgent, PlanningStep, LiteLLMModel, MultiStepAgent, MemoryStep, FinalAnswerStep
from agents.agents import init_retriever_agent, init_translator_agent, init_upload_agent, init_web_agent
from agents.tools import WriterTool
from agents.memory import FileUploadStep
from agents.structure_output import FinalAnswer
from streamlit_funcs.stream import stream_text
import ollama
import torch
import time
from random import randint

# %%
import streamlit as st
from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
# from streamlit_jupyter import StreamlitPatcher
import argparse
from threading import Thread, Condition
from queue import Queue
import asyncio
from io import BytesIO
import json
import jsonref
import os
import gc

def display_plan():
        """Display the plan in a formatted way."""
        status.markdown("### Agent Plan")
        status.write_stream(stream_text(st.session_state.current_plan))

def get_choice():
    st.session_state.awaiting_choice = False
    if not st.session_state.get('modify'):
        if st.session_state.get('approve') == True:
            status.write_stream(stream_text('Continuing with original plan...'))
        st.session_state.planning_status = False

def modify_plan():
    try:
        for i, step in st.session_state.agent.memory.steps:
            if isinstance(step, PlanningStep):
                st.session_state.agent.memory.steps[i] = st.session_state.modified_plan
    except:
        st.session_state.agent.memory.steps.append(st.session_state.modified_plan)
    status.write_stream(stream_text('Continuing with modified plan...'))
    st.session_state.planning_status = False

def get_planning_status():
    return not st.session_state.planning_status

def hitl(original_plan):
    if not st.session_state.get('planning_status') and 'awaiting_choice' not in st.session_state:
        st.session_state.awaiting_choice = True
        st.session_state.planning_status = True
        st.session_state.current_plan = original_plan
        st.session_state.awaiting_plan_approval = True
        st.session_state.awaiting_modification = True

        with st.form('get_approval'):
            display_plan()
            st.write_stream(stream_text('Approve current plan?'))
            left, middle, right = st.columns(3)    
            left.form_submit_button('Approve', on_click=get_choice, key='approve')
            middle.form_submit_button('Modify', on_click=get_choice, key='modify')
            right.form_submit_button('Cancel', on_click=get_choice, key='cancel')


# %%
gc.collect()

# %%
def get_answer_schema():
    schema = FinalAnswer.model_json_schema(mode='validation')
    schema = jsonref.replace_refs(schema, jsonschema=True)
    print(schema, flush=True)
    del schema['$defs']
    print(schema, flush=True)
    json_schema = {
        'type': 'json_schema',
        'json_schema': {
            'schema': schema
        }
    }

    json_schema = json.dumps(json_schema, indent=2)
    return json_schema

# %%
def init_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, help='Backbone model for agent.', default='devstral-small-2:24b-cloud')
    return parser

def stream_steps(execution):
    for step in execution:
        if not isinstance(step, FinalAnswerStep):
            yield step
        else:
            st.session_state.final_answer = step

# %%
def upload_file(docs, agent):
    """
    Step callback that interrupts the agent after a user shares a file.
    This gives an option to the user whether or not they want the file stored in the vector database or not.
    """
    if isinstance(docs, BytesIO):
        upload = st.session_state.get("upload_file")
        if upload:
            agent.memory.steps.append(FileUploadStep(task='Upload the following document(s) to the vector database by calling the document_uploader agent.', task_docs=docs))
            return
        else:
            agent.memory.steps.append(FileUploadStep(task='Store the following document(s) in memory only through the document_retrieval agent.', task_docs=docs))
            return
    else:
        return

condition = Condition()
queue = Queue()

def interrupt_after_plan(memory_step, agent):
    """
    Step callback that interrupts the agent after a planning step is created.
    This allows for user interaction to review and potentially modify the plan.
    """
    if isinstance(memory_step, PlanningStep):
        global hitl_thread
        plan = memory_step.plan
        print(f"{type(plan)}\n\n{plan}")
        if not isinstance(plan, str):
            if isinstance(plan, list):
                plan = ' '.join(plan)

        hitl(plan)

        with condition:
            condition.wait_for(get_planning_status)
        return

def init_agent():
    with st.spinner("Loading agent..."):
        _INSTRUCTIONS = f"""
You are a research assistant specializing in space science. Your role is to:
- Help brainstorm and refine research ideas
- Search and organize academic literature and resources
- Access databases and perform web searches when needed

When the user communicates in a language other than English, translate their query to English before performing searches or accessing resources, then translate your response back into the user's original language.

The answer should contain the following:
```
{get_answer_schema()} -> str
```

Your final_answer SHOULD NOT resemble a JSON dictionary. List types in the dictionary should be formatted as numbered lists, bullet points, or other formatted lists.
Use the writer_tool to convert the query results to natural language (i.e. a report-like format, using paragraphs, bullet points, numbered lists, etc.) for the final_answer. 
"""
        model = LiteLLMModel(
            f'ollama/{model_id}',
            api_base='https://ollama.com' if 'cloud' in model_id else 'http://localhost:11434', 
            api_key=os.environ['OLLAMA_API_KEY'] if 'cloud' in model_id else None,
            num_ctx=4096*4,
            # format=FinalAnswer.model_json_schema()
            )
        
        writer_tool = WriterTool()
        translator_agent = init_translator_agent(model)
        retriever_agent = init_retriever_agent(model)
        web_agent = init_web_agent(model)
        uploader_agent = init_upload_agent(model)

        agent = CodeAgent(
                tools=[writer_tool],
                model=model,
                instructions=_INSTRUCTIONS,
                managed_agents=[translator_agent, retriever_agent, web_agent, uploader_agent],
                add_base_tools=True,
                additional_authorized_imports=['requests', 'numpy', 'pandas', 'matplotlib'],
                name='client_agent',
                stream_outputs=True,
                description='answers user queries based on information retrieved.',
                # use_structured_outputs_internally=True,
                planning_interval=5,
                verbosity_level=1,
                step_callbacks={PlanningStep: interrupt_after_plan},
            )

    return agent

# def run_agent(prompt):
#    return agent.run(prompt.text, stream=False, reset=False, additional_args={'documents': prompt.files} if prompt.files else None)

# %%
if __name__ == '__main__':

    parser = init_parser()
    args = parser.parse_args()

    st.title('Space Research Agent 🚀')


    model_id = args.model
    global status
    global ctx
    ctx = get_script_run_ctx()
    st.session_state.agent = init_agent()

    if 'messages' not in st.session_state:
        st.session_state.messages = []

    if 'awaiting_plan_approval' not in st.session_state:
        st.session_state.awaiting_plan_approval = None
    if 'plan_decision' not in st.session_state:
        st.session_state.plan_decision = None
    if 'current_plan' not in st.session_state:
        st.session_state.current_plan = None
    if 'awaiting_modification' not in st.session_state:
        st.session_state.awaiting_modification = None
    if 'agent_task' not in st.session_state:
        st.session_state.agent_task = []

    if st.session_state.get('cancel'):
        st.session_state.agent.interrupt()
        st.session_state.executing = False

    for message in st.session_state.messages:
        with st.chat_message(message['role']):
            if isinstance(message['content'], str) or hasattr(message['content'], 'text'):
                st.markdown(message['content'].text if hasattr(message['content'], 'text') else message['content'])
            else:
                message['content']
    if st.session_state.get('executing'):
        with st.chat_message('assistant'):
            status = st.status(label='Thinking...', expanded=True)
            if status.button("Stop execution", key='cancel'):
                st.session_state.agent.interrupt()
                status.update(label="Execution cancelled", expanded=False, state='error')
                st.session_state.executing = False
            if st.session_state.get('modify'):
                with st.form("modify_plan"):  
                    st.write_stream(stream_text('Enter your modifications:'))       
                    st.text_area("Modified plan: ", value=st.session_state.current_plan, key='modified_plan')
                    st.form_submit_button("Enter", on_click=modify_plan)
        with st.chat_message('assistant'):
            st.session_state.response = st.session_state.agent.run(st.session_state.agent_task[-1].text, stream=False, reset=False, additional_args={'documents': st.session_state.agent_task[-1].files} if st.session_state.agent_task[-1].files else None)
            status.update(label="Done!", expanded=False, state='complete')
            st.write_stream(stream_text(st.session_state.response))
    
            

    if prompt := st.chat_input(accept_file='multiple'):
        st.session_state.messages.append({"role": "user", "content": prompt.text})
        st.session_state.agent_task.append(prompt)

        with st.chat_message("user"):
            st.markdown(prompt.text)


        with st.chat_message("assistant"):
            if not st.session_state.get('executing'):
                st.session_state.queue = Queue()
                status = st.status(label='Thinking...', expanded=True)
                st.session_state.executing = True
                st.session_state.response = st.session_state.agent.run(prompt.text, stream=False, reset=False, additional_args={'documents': prompt.files} if prompt.files else None)
                # agent_thread = Thread(target=st.session_state.queue.put(run_agent(prompt)))
                # agent_thread = add_script_run_ctx(agent_thread, ctx)
                # agent_thread.start()
                # agent_thread.join()

                if status.button("Stop execution"):
                    st.session_state.agent.interrupt()
                    status.update(label="Execution cancelled", expanded=False, state='error')
                    st.session_state.executing = False



