import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.3,
    max_tokens=800,
)

SYSTEM_PROMPT = """You are a senior technical recruiter with deep knowledge of the tech industry.
Given a job role or field, generate a realistic and detailed job description.
Focus heavily on required technical skills, tools, and technologies.
Also include 3-4 soft skills.
Keep it under 300 words. No fluff, just requirements."""


def generate_jd_from_role(role: str) -> str:
    """
    Given a role like 'ML Engineer' or 'Backend Developer',
    generate a realistic JD using LLM.
    """
    print(f"🤖 [JD Generator] Generating JD for role: {role}")

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Generate a job description for: {role}"),
    ]

    response = llm.invoke(messages)
    jd = response.content.strip()

    print(f"✅ [JD Generator] JD generated ({len(jd.split())} words)")
    return jd