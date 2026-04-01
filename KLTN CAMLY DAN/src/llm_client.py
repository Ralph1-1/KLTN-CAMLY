import os
from openai import OpenAI
from dotenv import load_dotenv
import logging

load_dotenv()

class LLMClient:
    def __init__(self, model_name="gpt-4o"):
        self.model_name = model_name
        
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            logging.warning("OPENAI_API_KEY not found in environment variables. Calls will fail unless set.")
            
        self.client = OpenAI(api_key=api_key)
        self.total_tokens_used = 0
        self.total_cost_estimate = 0.0  # Optional tracking

    def predict_sentiment(self, text, memory_context=None):
        """
        Calls OpenAI to predict sentiment. Returns 1 for positive, 0 for negative.
        memory_context should be a string of previously labeled examples if using RM.
        """
        system_prompt = (
            "You are a sentiment analysis engine. "
            "Given a sentence, classify the sentiment as 'positive' or 'negative'. "
            "Reply with exactly one word: 'positive' or 'negative'."
        )
        
        user_prompt = ""
        if memory_context:
            user_prompt += f"Here are some previous examples for context:\n{memory_context}\n\n"
        
        user_prompt += f"Now, classify this sentence:\n'{text}'"

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3,
                max_tokens=10
            )
            
            # Track usage
            if response.usage:
                self.total_tokens_used += response.usage.total_tokens
                
            prediction = response.choices[0].message.content.strip().lower()
            
            # Map back to integer labels typical for SST2 (0: negative, 1: positive)
            if "positive" in prediction:
                return 1
            elif "negative" in prediction:
                return 0
            else:
                logging.warning(f"Unexpected LLM output: {prediction}, defaulting to 0.")
                return 0
                
        except Exception as e:
            logging.error(f"LLM call failed: {e}")
            return -1  # Error state
