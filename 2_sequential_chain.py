from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
os.environ["LANGCHAIN_PROJECT"] = "Sequential LLM APP"
load_dotenv()

prompt1 = PromptTemplate(
    template='Generate a detailed report on {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='Generate a 5 pointer summary from the following text \n {text}',
    input_variables=['text']
)

model1 =ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.6)

model2 =ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.4)
parser = StrOutputParser()

chain = prompt1 | model1| parser | prompt2 | model2 | parser
config = {
    'tags' : ["llm app" , 'report generation', 'summerization'],
    'metadata' : {'model1' : 'gemini-1.5-flash', 'model2': 'gemini-2.5-flash', 'temperature1': 0.6, 'temperature2': 0.4},
}
result = chain.invoke({'topic': 'Unemployment in India'} , config=config)

print(result)
