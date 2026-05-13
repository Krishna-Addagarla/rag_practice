from groq import Groq
import json

# Initialize Groq client
client = Groq(
    api_key="YOUR_GROQ_API_KEY"
)

# Example raw OCR text extracted from a business card
raw_text = """
John Doe
Senior Software Engineer

TechNova Solutions Pvt Ltd

Email: john.doe@technova.com
Phone: +91 9876543210
Website: www.technova.com

Address:
Madhapur, Hyderabad, Telangana
"""

# Prompt LLM to structure the data
prompt = f"""
Extract the business card information from the following raw text.

Return ONLY valid JSON.

Raw Text:
{raw_text}

Expected JSON format:
{{
  "name": "",
  "job_title": "",
  "company": "",
  "email": "",
  "phone": "",
  "website": "",
  "address": ""
}}
"""

response = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[
        {
            "role": "system",
            "content": "You extract structured information from business cards."
        },
        {
            "role": "user",
            "content": prompt
        }
    ],
    temperature=0
)

result = response.choices[0].message.content

print(result)

# Optional: Convert response string to Python dict
data = json.loads(result)

print("\nParsed JSON:")
print(data)