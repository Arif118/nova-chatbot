from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

# 1. Connect LangChain to our local Qwen3 model
llm = ChatOllama(
    model="qwen3:4b-q4_K_M",
    temperature=0.3,
    num_predict=300
)

# 2. Define the assistant's behavior
system_message = SystemMessage(
    content="You are a helpful AI programming tutor "
            "Explain concepts using simple English."
)

question = ""
while(True):
    # 3. Get input from the user
    question = input("You: ")
    if (question == "q"):
        break
    # 4. Send the question to Qwen3
    response = llm.invoke([
        system_message,
        HumanMessage(content=question)
    ])

    # 5. Display the answer
    print("\nQwen3:", response.content)
    
print('finished')
