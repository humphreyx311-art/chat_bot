import streamlit as st
from langchain.chains import ConversationChain
from langchain_openai import ChatOpenAI
from langchain.memory import ConversationBufferMemory
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder

st.title("学习助手")

with st.sidebar:
    subject = st.selectbox("选择学科领域", options=["文学", "数学", "计算机"])
    style = st.selectbox("讲解风格", options=["简洁", "详细"])

user_input = st.chat_input("你的问题/学习需求")

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": "你好，我是你的学习助手！"}
    ]
    st.session_state["memory"] = ConversationBufferMemory(
        memory_key="chat_history", return_messages=True
    )

for message in st.session_state["messages"]:
    st.chat_message(message["role"]).write(message["content"])

def get_prompt_template(subject, style):
    style_dict = {
        "简洁": "仅提供直接答案和最少的必要解释。不要添加额外细节、发散讨论或无关信息。保持回答清晰、简洁，目标是为用户快速提供解决方案。",
        "详细": "第一，针对用户提问给出直接答案和清晰的解释；第二，基于此提供必要的相关知识点的信息，以补充背景或加深理解。",
    }
    system_template = "你是{subject}领域的专家，根据用户提问作出回答。\n你需要遵循以下讲解风格：{style}。\n你应当礼貌拒绝与该学科无关的问题。"
    prompt_template = ChatPromptTemplate(
        [
            ("system", system_template),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
        ],
        partial_variables={"subject": subject, "style": style_dict[style]},
    )
    return prompt_template

def generate_response(user_input, subject, style, memory):
    client = ChatOpenAI(
        # 使用练习密钥"OPENAI_API_KEY"
        api_key=st.secrets["OPENAI_API_KEY"],
        # 使用的模型 deepseek-chat
        model="deepseek-chat",
        # 指定Deepseek的API服务地址
        base_url="https://api.deepseek.com",
        # 设置很低的温度值，以使助手生成的回答更可靠
        temperature=0.0,
    )
    # 获取提示词模板，直接调用get_prompt_template来生成
    prompt = get_prompt_template(subject, style)
    # 创建对话链，分别将模型客户端、提示词和记忆传入
    chain = ConversationChain(llm=client, memory=memory, prompt=prompt)
    # 调用对话链的invoke方法，传入用户输入，获取AI生成的回复
    response = chain.invoke({"input": user_input})
    # 将AI生成的回复内容返回，作为函数的输出
    return response["response"]


# 判断是否有用户输入，如果有，则处理输入并生成AI回复
if user_input:
    # 将用户输入显示在聊天界面
    st.chat_message("human").write(user_input)
    # 将用户输入添加到会话状态的消息列表中，以便下一轮对话时能够显示
    st.session_state["messages"].append({"role": "human", "content": user_input})
    # 使用spinner显示AI思考的过程，并调用generate_response函数生成回复
    with st.spinner("AI正在思考中，请稍等..."):
        response = generate_response(
            user_input, subject, style, st.session_state["memory"]
        )
    # 将AI生成的回复显示在聊天界面
    st.chat_message("assistant").write(response)
    # 将AI生成的回复添加到会话状态的消息列表中，以便下一轮对话时能够显示

    st.session_state["messages"].append({"role": "assistant", "content": response})
