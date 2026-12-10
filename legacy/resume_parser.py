import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel
import time

load_dotenv()
my_api_key=os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("api key not found....errorrr...get it done")

client=Groq(api_key=my_api_key)
model="openai/gpt-oss-120b"
role="user"

jd="""Description
Software Development Engineer 6 months Internship – 2027 (In-Person)

Introduction
At Amazon, we hire the best minds in technology to innovate and build on behalf of our customers. The intense focus we have on our customers is why we are one of the world’s most beloved brands – customer obsession is part of our company DNA. Our interns write real software and collaborate with a select group of experienced software development engineers (SDEs) who guide interns on projects that matter to our customers. As an intern, you will be matched to a manager and a mentor. You will have the opportunity to influence the evolution of Amazon technology and lead mission critical projects early in your career. Your design, code, and raw smarts will contribute to solving some of the most complex technical challenges in the areas of distributed systems, data mining, automation, optimization, scalability, and security – just to name a few. In addition to working on an impactful project, you will have the opportunity to engage with Amazonians for both personal and professional development, expand your network, and participate in activities with other interns throughout your internship. No matter the location of your internship, we give you the tools to own your project and learn in a real-world setting. Many of our technologies overlap, and you would be hard pressed to find a team that is not using Amazon Web Services (AWS), touching the catalogue, or iterating services to better personalize for customers. If this opportunity interests you, apply and come chart your own path at Amazon.

Job location
By applying to this position your application will be considered for all locations we hire for in India. This includes but is not limited to Bengaluru, Chennai, Hyderabad, Delhi, Mumbai and Pune.

Duration and Timelines
Amazon internships are full-time (40 hours/week) for 24 - 26 consecutive weeks (six months) with start dates between January - June 2027

Please note that Amazon internships require full-time commitment during the duration of the internship. During the course of internship, interns should not have any conflicts including but not limited to academic projects, classes or other internships/employment. Any exam related details must be shared with the hiring manager to plan for absence during those days. Specific team norms around working hours will be communicated by the hiring/ reporting manager at the time of commencement of internship. Candidates receiving internship will be required to submit declaration of their availability to complete the entire duration of internship duly signed by a competent authority at their University. Internship offer will be subjected to successful submission of the declaration.

Key job responsibilities
• Collaborate with experienced cross-disciplinary Amazonians to conceive, design, and bring innovative products and services to market.
• Design and build innovative technologies in a large distributed computing environment, and help lead fundamental changes in the industry.
• Create solutions to run predictions on distributed systems with exposure to innovative
technologies at incredible scale and speed.
• Build distributed storage, index, and query systems that are scalable, fault-tolerant, low cost, and easy to manage/use.
• Ability to design and code the right solutions starting with broadly defined problems.
• Work in an agile environment to deliver high-quality software.
Basic qualifications
Knowledge of computer science fundamentals such as object-oriented design, operating systems, algorithms, data structures, and complexity analysis
Knowledge of programming languages such as C/C++, Python, Java or Perl
Currently enrolled in a Bachelor’s or Master’s Degree in Computer Science, Computer Engineering, or related field at time of application -Year of Graduation 2027
Preferred qualifications
Previous technical internship(s).
Experience with distributed, multi-tiered systems, algorithms, and relational databases.
Experience in optimization mathematics such as linear programming and nonlinear optimization.
Effectively articulate technical challenges and solutions.
Adept at handling ambiguous or undefined problems as well as ability to think abstractly."""

class JD(BaseModel):
    role: str
    req_skills: list[str]
    preferred_skills: list[str]
    min_exp: float | None
    education_requirements: list[str]
    responsibilities: list[str]
    
jd_schema=JD.model_json_schema()

sys_prompt=f"""You are an expert HR assistant.
Your job is to analyze the job descriptions and extract the structured information from it.
Return only valid JSON matching this schema {jd_schema}.

IMPORTANT:
Do not return the schema itself.
Do not return fields like "Properties","type" or "title"
Fill the schema with actual information extracted from the job description.

If minimum experience is not mentioned in the job description, return null for that field.
If information for a field is not mentioned in the job description, return an empty list for that field.
Do not invent information.
"""

user_prompt=f"""Analyze the following job description: {jd}  """

msg_system={
    "role": "system",
    "content": sys_prompt
}
msg_user={
    "role": "user",
    "content": user_prompt
}
response_format={
    "type":"json_object"
}

msgs=[msg_system,msg_user]
response=client.chat.completions.create(model=model,messages=msgs,response_format=response_format)
ans=response.choices[0].message.content
raw_json=ans

import json
job_data=json.loads(raw_json)
job=JD(**job_data)
print(job.min_exp)
print(job.education_requirements)

class MatchResult(BaseModel):
    score: float
    details: dict

class Experience(BaseModel):
    company: str | None = None
    role: str | None = None
    duration: str | None = None
    description: str | None = None
    skills_used: list[str] = []

class Resume(BaseModel):
    name: str | None = None
    email: str | None = None
    phone: str | None = None
    total_exp_years: float | None = None
    skills: list[str] = []
    experiences: list[Experience] = []
    education: list[str] = []
    projects: list[str] = []
    certifications: list[str] = []
    
resume_schema=Resume.model_json_schema()

def final_score(job,resume):
    match_schema=MatchResult.model_json_schema()
    prompt=f"""
    You are a HR recruiter.
    Compare the candidate's resume with the Job Description.
    JOB DESCRIPTION: {job.model_dump_json()}
    CANDIDATE RESUME: {resume.model_dump_json()}
    Return a JSON object matching this schema: {match_schema}
    GIVE ME:
    
    1. Candidate name
    2. Matching skills
    3. Missing important skills
    4. Whether experience requirement is met
    5. Overall match percentage from 0 to 100
    6. A short final verdict
    
    Keep the response concise and easy to read.
    """
    
    message={
        "role": "user",
        "content": prompt
    }
    msgs=[message]
    response_format={
        "type":"json_object"
    }
    response=client.chat.completions.create(model=model,messages=msgs,response_format=response_format)
    data=json.loads(response.choices[0].message.content)
    return MatchResult(**data)

def parse_resume(resume_text):
    system_prompt = f"""
    You are an expert resume parser.

    Extract information from the resume based on its meaning,
    not only based on exact section headings.

    Different resumes may use different headings.

    For example:
    - Experience
    - Professional Experience
    - Work History
    - Employment
    - Internships

    These may all contain relevant experience.

    Skills may also appear in the skills section, work experience,
    internships or projects.

    Return ONLY valid JSON matching this schema:

    {resume_schema}

    Important rules:

    1. Do not invent information.
    2. If a value is not available, return null.
    3. If a list has no information, return an empty list.
    4. Include internships inside experiences.
    5. Extract skills mentioned across the entire resume.
    """
    
    user_prompt = f"Parse the following resume: {resume_text}"

    msg_system = {
        "role": "system",
        "content": system_prompt
    }
    msg_user = {
        "role": "user",
        "content": user_prompt
    }
    msgs=[msg_system, msg_user]
    response_format = {
        "type": "json_object"
    }
    response=client.chat.completions.create(model=model, messages=msgs, response_format=response_format)
    raw_json = response.choices[0].message.content
    resume_data = json.loads(raw_json)
    return Resume(**resume_data)

from pypdf import PdfReader
from docx import Document
def read_pdf(file_path):
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text
    
def read_docx(file_path):
    document=Document(file_path)
    text=""
    for para in document.paragraphs:
        if para.text.strip():
            text+=para.text.strip()+"\n"
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    text+=cell.text.strip()+"\n"
    return text

def read_resume(file_path):
    if file_path.suffix.lower() == ".pdf":
        return read_pdf(file_path)
    elif file_path.suffix.lower() == ".docx":
        return read_docx(file_path)
    else:
        raise ValueError("Unsupported file format")
    

resume_folder=Path("resumes")
all_results=[]
for resume_file in resume_folder.iterdir():
    if resume_file.suffix.lower() not in [".pdf", ".docx"]:
        continue
    print("\nProcessing:", resume_file.name)
    resume_text=read_resume(resume_file)
    parsed_resume=parse_resume(resume_text)
    time.sleep(5)
    result=final_score(job,parsed_resume)
    time.sleep(5)
    print("Score: ",result.score)
    all_results.append({
        "name": parsed_resume.name,
        "score": result.score,
        "details": result.details
    })
all_results.sort(key=lambda x: x["score"], reverse=True)
top2=all_results[:2]
worst2=all_results[-2:]

print("TOP 2 CANDIDATES")
for candidate in top2:

    print(
        candidate["name"],
        "-",
        candidate["score"],
        "%"
    )

    print(candidate["details"])

print("LOWEST 2 CANDIDATES")
for candidate in worst2:

    print(
        candidate["name"],
        "-",
        candidate["score"],
        "%"
    )
    print(candidate["details"])
    
        