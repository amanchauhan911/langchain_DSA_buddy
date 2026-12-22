import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# 1. Define the Schema (Fixed a couple of tiny typos for professionalism!)
class CoverLetter(BaseModel):
    company_name: str = Field(description="The name of the company being applied to")
    role: str = Field(description="The specific job title being applied for")
    intro: str = Field(description="A strong, engaging opening paragraph expressing interest")
    body_paragraphs: list[str] = Field(description="A list of 2-3 paragraphs highlighting relevant skills and experiences matching the JD") 
    sign_off: str = Field(description="A professional closing statement and sign-off")

# 2. Setup the LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite", # Sticking to the reliable, free model
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.2
)

# ✨ THE MAGIC LINE: This replaces the manual PydanticOutputParser entirely!
# It forces the LLM to output exactly this schema, with no markdown, no errors.
structured_llm = llm.with_structured_output(CoverLetter)

# 3. Create the Prompt (No more {format_instructions} needed!)
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert career coach and professional resume writer. "
               "Your task is to write a highly tailored, persuasive cover letter based on the candidate's resume and the job description."),
    ("human", "Resume:\n{resume}\n\nJob Description:\n{job_description}")
])

# 4. The Inputs
resume_text = """
Aman Chauhan 
B.Tech Graduate, 2026 | Bengaluru, India 
Skills: Java, Python, DSA, OOP, LangChain, AI Agents 
Experience: Built AI portfolio projects, solved 300+ LeetCode problems.
"""

jd_text = """
Software Engineer Intern at TechCorp 
Looking for a passionate grad to build AI features. Must know Python and LLMs.
"""

# 5. Execute and Parse (So much cleaner!)
print("Generating your cover letter... please wait.\n")

chain = prompt | structured_llm

try:
    # Invoke the CHAIN, not structured_llm directly
    parsed_cover_letter = chain.invoke({
        "resume": resume_text,
        "job_description": jd_text
    })

    # Print the results beautifully!
    print("=" * 60)
    print(f"📄 COVER LETTER FOR: {parsed_cover_letter.company_name}")
    print(f"💼 ROLE: {parsed_cover_letter.role}")
    print("=" * 60 + "\n")
    
    print(parsed_cover_letter.intro)
    print()
    for paragraph in parsed_cover_letter.body_paragraphs:
        print(paragraph)
        print()
    print(parsed_cover_letter.sign_off)
    print("\n" + "=" * 60)

except Exception as e:
    print(f"\n❌ Oops! Something went wrong.")
    print(f"Error details: {e}")