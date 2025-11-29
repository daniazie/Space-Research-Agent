from smolagents import CodeAgent, PlanningStep, TransformersModel, ActionStep, TaskStep
import streamlit as st
from agents.agents import init_retriever_agent, init_translator_agent, init_web_agent, init_upload_agent
from agents.memory import FileUploadStep
from streamlit.runtime.uploaded_file_manager import UploadedFile
import torch
import gc

@st.cache_resource
def init_agent():
    from transformers import BitsAndBytesConfig

    _INSTRUCTIONS = """
You are a research assistant specializing in space science. Your role is to:
- Help brainstorm and refine research ideas
- Search and organize academic literature and resources
- Access databases and perform web searches when needed

When the user communicates in a language other than English, translate their query to English before performing searches or accessing resources, then translate your response back into the user's original language.
"""

    
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True
    )


    model = TransformersModel(model_id='google/gemma-3-4b-it', device_map='auto', max_new_tokens=4096, torch_dtype=torch.bfloat16, model_kwargs={'quantization_config': quantization_config, 'offload_buffers': True})

    translator_agent = init_translator_agent(model)
    retriever_agent = init_retriever_agent(model)
    web_agent = init_web_agent(model)
    uploader_agent = init_upload_agent(model)

    def display_plan(plan_content):
        """Display the plan in a formatted way."""
        st.markdown("### Agent Plan")
        st.write_stream(plan_content)


    def get_user_choice():
        """Get user's choice for plan approval."""
        while True:
            st.write_stream("Choose an option:\n1. Approve plan\n2. Modify plan\n3. Cancel\n")
            choice = st.chat_input('Your choice (1-3): ', key='user_choice')
            if choice in ["1", "2", "3"]:
                return (int(choice))
            st.write_stream("Invalid choice. Please enter 1, 2, or 3.")

    def get_modified_plan(original_plan):
        """Allow user to modify the plan"""
        st.write_stream(f"Current plan:\n{original_plan}")
        st.write_stream("Enter your modified plan:")
        plan = st.chat_input('Your plan.', key='modified_plan')
        return plan if plan else original_plan

    def interrupt_after_plan(memory_step, agent):
        """
        Step callback that interrupts the agent after a planning step is created.
        This allows for user interaction to review and potentially modify the plan.
        """

        if isinstance(memory_step, PlanningStep):
            display_plan(memory_step.plan)
        
        choice = get_user_choice()

        if choice == 1:
            st.write_stream("Plan approved! Continuing execution...")
            return
        elif choice == 2:
            modified_plan = get_modified_plan(memory_step.plan)
            memory_step.plan = modified_plan

            st.write_stream('Plan updated!')
            display_plan(modified_plan)
            st.write_stream('Continuing with modified plan...')
            return
        else:
            print("Execution cancelled by user.")
            agent.interrupt()
            return
    
    def upload_choice():
        """
        Gets user's choice for file upload.
        """
        st.write_stream("Do you want to store the file in the database?")
        if st.button("Yes"):
            return True
        elif st.button('No'):
            return False
        
    def upload_file(docs, agent):
        """
        Step callback that interrupts the agent after a user shares a file.
        This gives an option to the user whether or not they want the file stored in the vector database or not.
        """

        if isinstance(docs, UploadedFile):
            choice = upload_choice()
            if choice:
                agent.memory.steps.append(FileUploadStep(task='Upload the following document(s) to the vector database by calling the document_uploader agent.', task_docs=docs))
                return
            else:
                agent.memory.steps.append(FileUploadStep(task='Store the following document(s) in memory in memory only through the document_retrieval agent.', task_docs=docs))
                return

    client_agent = CodeAgent(
            tools=[],
            model=model,
            instructions=_INSTRUCTIONS,
            managed_agents=[translator_agent, retriever_agent, web_agent, uploader_agent],
            add_base_tools=True,
            name='client_agent',
            description='answers user queries based on information retrieved.',
            use_structured_outputs_internally=True,
            planning_interval=5,
            step_callbacks={PlanningStep: interrupt_after_plan, FileUploadStep: upload_file},
            stream_outputs=True,
        )
    
    torch.xpu.empty_cache()
    gc.collect()

    return client_agent

if __name__ == '__main__':
    st.title('Space Research Agent 🚀')

    if 'history' not in st.session_state:
        st.session_state.history = []

    with st.spinner("Loading agents..."):
        agent = init_agent()

    
    for message in st.session_state.history:
        with st.chat_message(message['role']):
            st.markdown(message['content'])