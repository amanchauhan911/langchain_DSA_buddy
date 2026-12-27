import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

load_dotenv()

# ---------------------------------------------------------
# 1. Schemas (Nested Pydantic models = OOP practice!)
# ---------------------------------------------------------
class SkillGap(BaseModel):
    matching_skills: list[str] = Field(description="Skills the candidate ALREADY has that match the JD")
    missing_skills: list[str] = Field(description="Skills the JD requires that are MISSING from the candidate's profile")

class DayPlan(BaseModel):
    day: int = Field(description="Day number, from 1 to 7")
    focus: str = Field(description="The main topic to study on this day")
    tasks: list[str] = Field(description="2-3 concrete, actionable tasks for the day")

class StudyPlan(BaseModel):
    days: list[DayPlan] = Field(description="A 7-day study plan, one entry per day")

# ---------------------------------------------------------
# 2. Setup LLM (your working model, no temperature since
#    the lite model ignores it — this kills that warning!)
# ---------------------------------------------------------
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
)

# ---------------------------------------------------------
# 3. Chain 1: The Gap Analyzer
# ---------------------------------------------------------
gap_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a technical recruiter. Compare the candidate's profile against the job description. "
               "Only list a skill as missing if the JD asks for it AND the profile does not mention it."),
    ("human", "Candidate profile:\n{profile}\n\nJob description:\n{job_description}")
])

gap_chain = gap_prompt | llm.with_structured_output(SkillGap)

# ---------------------------------------------------------
# 4. The Glue: transforms Chain 1's output into Chain 2's input
# ---------------------------------------------------------
def gap_to_plan_input(gap: SkillGap) -> dict:
    # Printing here lets us SEE the data flowing through the pipeline!
    print("✅ Skills you already have:", ", ".join(gap.matching_skills))
    print("🎯 Skills to learn:", ", ".join(gap.missing_skills) or "None!", "\n")

    # Empty string is 'falsy' in Python — the 'or' gives a fallback
    skills = ", ".join(gap.missing_skills) or "No major gaps — suggest advanced practice for existing skills"
    return {"missing_skills": skills}

# ---------------------------------------------------------
# 5. Chain 2: The Study Planner (customized to YOUR schedule!)
# ---------------------------------------------------------
plan_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a study coach for a fresh graduate. Build a realistic 7-day study plan. "
               "The candidate already practices Java DSA every morning, so schedule new topics "
               "in afternoon/evening slots. Order topics from foundational to advanced. "
               "Each day needs 2-3 concrete tasks."),
    ("human", "Missing skills to cover in 7 days:\n{missing_skills}")
])

plan_chain = plan_prompt | llm.with_structured_output(StudyPlan)

# ---------------------------------------------------------
# 6. THE FULL PIPELINE — this is Phase 4's big idea!
# ---------------------------------------------------------
full_chain = gap_chain | RunnableLambda(gap_to_plan_input) | plan_chain

# ---------------------------------------------------------
# 7. Inputs
# ---------------------------------------------------------
my_profile = """
Aman Chauhan — B.Tech 2026, Bengaluru
Skills: Java, Python, DSA, OOP, LangChain, AI agents, Git
Projects: DSA explainer bot, cover letter generator (structured output), mock interviewer with chat memory
"""

jd_text = """
Junior AI Engineer at TechCorp
Requirements: Python, LangChain or LlamaIndex, REST APIs (FastAPI), Docker,
basic AWS, vector databases (FAISS/Chroma), SQL, Git.
"""

# ---------------------------------------------------------
# 8. Run the pipeline
# ---------------------------------------------------------
print("Analyzing skill gap and building your 7-day plan...\n")

try:
    plan = full_chain.invoke({"profile": my_profile, "job_description": jd_text})

    print("=" * 60)
    print("📚 YOUR 7-DAY STUDY PLAN")
    print("=" * 60)
    for d in plan.days:
        print(f"\nDay {d.day}: {d.focus}")
        for t in d.tasks:
            print(f"  - {t}")
    print("\n" + "=" * 60)

except Exception as e:
    # Dev Mindset: errors are just the computer asking for clarification!
    print(f"\n❌ Oops! Error: {e}")