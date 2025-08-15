# main.py

import os
import json
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
import google.generativeai as genai
from groq import Groq

# --- SETUP AND CONFIGURATION ---

# Load API keys from the .env file
load_dotenv()

# Configure the APIs
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

genai.configure(api_key=GEMINI_API_KEY)
groq_client = Groq(api_key=GROQ_API_KEY)

# --- AGENT 1: THE RESEARCH AGENT ---

def get_relevant_links(topic: str):
    """
    Uses Tavily to search for a topic and saves a list of relevant URLs to a file.
    """
    print(f"--- AGENT 1: Researching topic: '{topic}' ---")
    url = "https://api.tavily.com/search"
    payload = json.dumps({
        "api_key": TAVILY_API_KEY,
        "query": f"latest news and in-depth articles about {topic}",
        "search_depth": "basic",
        "include_answer": False,
        "max_results": 7
    })
    headers = {'Content-Type': 'application/json'}
    
    try:
        response = requests.post(url, headers=headers, data=payload)
        response.raise_for_status()
        results = response.json()
        urls = [result['url'] for result in results['results']]
        
        with open('research_output.json', 'w') as f:
            json.dump(urls, f)
            
        print(f"--- Successfully compiled {len(urls)} links. Output saved to research_output.json ---")
    except Exception as e:
        print(f"--- ERROR in Research Agent: {e} ---")
        return False
    return True

# --- HELPER FUNCTION FOR SCRAPING ---

def scrape_text_from_url(url: str) -> str:
    """Scrapes the main text content from a given URL."""
    try:
        response = requests.get(url, timeout=15, headers={'User-Agent': 'Mozilla/5.0'})
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'html.parser')
        paragraphs = soup.find_all('p')
        text = ' '.join([p.get_text() for p in paragraphs])
        return text.strip()
    except requests.RequestException as e:
        print(f"    - Warning: Could not scrape {url}. Reason: {e}")
        return ""

# --- AGENT 2: THE SUMMARIZATION AGENT ---

def summarize_content(topic: str):
    """
    Scrapes content from URLs and summarizes it using Google Gemini.
    """
    print("\n--- AGENT 2: Summarizing content ---")
    try:
        with open('research_output.json', 'r') as f:
            urls = json.load(f)
    except FileNotFoundError:
        print("--- ERROR: research_output.json not found. Please run the research agent first. ---")
        return False
        
    all_text = ""
    for url in urls:
        print(f"  - Scraping: {url[:80]}...")
        all_text += scrape_text_from_url(url) + "\n\n"

    if not all_text.strip():
        print("--- ERROR: No content could be scraped. Aborting summarization. ---")
        return False

    print("  - Content scraped. Sending to Gemini for summarization...")
    model = genai.GenerativeModel('gemini-1.5-flash')
    
    prompt = f"""
    Based on the following text compiled from multiple articles on the topic "{topic}", 
    create a concise, factual, and neutral summary. 
    Focus on the key points, data, important names, and main conclusions.
    Organize the summary into clear bullet points.

    --- START OF COMPILED TEXT ---
    {all_text[:20000]} 
    --- END OF COMPILED TEXT ---
    """
    
    try:
        response = model.generate_content(prompt)
        summary = response.text
        
        with open('summary_output.txt', 'w') as f:
            f.write(summary)
            
        print("--- Successfully summarized content. Output saved to summary_output.txt ---")
    except Exception as e:
        print(f"--- ERROR in Summarization Agent: {e} ---")
        return False
    return True

# --- AGENT 3: THE ARTICLE GENERATION AGENT ---

def generate_article_with_groq(topic: str):
    """
    Generates a news article using Groq and Llama 3 based on the summary.
    """
    print("\n--- AGENT 3: Generating final article with Groq/Llama3 ---")
    try:
        with open('summary_output.txt', 'r') as f:
            summary = f.read()
    except FileNotFoundError:
        print("--- ERROR: summary_output.txt not found. Please run the summarization agent first. ---")
        return False

    prompt = f"""
    You are an expert news journalist writing for a major international publication. Your task is to write a high-quality, engaging, and well-structured news article on the topic: "{topic}".

    Use the provided factual summary as the primary source of information. You MUST ground your article in these facts. Do not invent information not present in the summary.

    --- KEY FACTS SUMMARY ---
    {summary}
    --- END OF SUMMARY ---

    Structure your article with:
    1. A compelling headline.
    2. An introductory paragraph that hooks the reader.
    3. A body of 3-5 paragraphs, expanding on the key points from the summary.
    4. A concluding paragraph that offers a final thought or looks to the future.

    Maintain a neutral, objective, and professional tone throughout.
    """
    
    print("  - Sending request to Groq API...")
    try:
        chat_completion = groq_client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama3-70b-8192",
        )
        article = chat_completion.choices[0].message.content
        
        with open('final_article.md', 'w') as f:
            f.write(article)
            
        print("--- Article generation complete! Output saved to final_article.md ---")
    except Exception as e:
        print(f"--- ERROR in Article Generation Agent: {e} ---")
        return False
    return True

# --- THE ORCHESTRATOR ---

if __name__ == "__main__":
    # Define the topic for the news article
    news_topic = ""
    while not news_topic.strip(): # Loop until the user enters some text
        news_topic = input("Please enter the news topic you want to generate an article about: \n> ")
        if not news_topic.strip():
            print("Topic cannot be empty. Please try again.")

    print(f"\n--- STARTING AI NEWS GENERATOR PIPELINE FOR TOPIC: '{news_topic}' ---")
    
    # Run the pipeline step-by-step
    if get_relevant_links(news_topic):
        if summarize_content(news_topic):
            if generate_article_with_groq(news_topic):
                print("\n--- PIPELINE COMPLETED SUCCESSFULLY! ---")
                with open('final_article.md', 'r') as f:
                    print("\n--- Generated Article Preview ---")
                    print(f.read())
            else:
                print("\n--- PIPELINE FAILED at Article Generation step. ---")
        else:
            print("\n--- PIPELINE FAILED at Summarization step. ---")
    else:
        print("\n--- PIPELINE FAILED at Research step. ---")
