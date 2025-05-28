import json
import os
from datetime import datetime
from openai import OpenAI

class DailyPlannerAgent:
    def __init__(self):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        
    def load_data(self, filename="student_data.json"):
        with open(filename, "r") as f:
            return json.load(f)
    
    def load_prompt(self, filename="system_prompt_planner.txt"):
        with open(filename, "r") as f:
            return f.read().strip()

    async def create_daily_plan(self, data):
        today = datetime.now().strftime("%A, %B %d, %Y")
        
        prompt = f"""
        Create TODAY's study plan for {data['student']['name']} - {today}
        
        ANALYZE THESE TRENDS:
        Weekly: {data['trends']['weekly']}
        Monthly: {data['trends']['monthly']}
        Attention: {data['attention_data']}
        
        Create a practical plan for TODAY with specific times and Lumina tool usage.
        """
        
        response = self.client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": self.load_prompt()},
                {"role": "user", "content": prompt}
            ],
            temperature=1.0,
            max_tokens=800
        )
        
        return response.choices[0].message.content

    def save_plan(self, plan):
        today = datetime.now().strftime("%Y-%m-%d")
        filename = f"daily_plan_{today}.txt"
        with open(filename, "w") as f:
            f.write(f"DAILY PLAN - {datetime.now().strftime('%A, %B %d, %Y')}\n")
            f.write("=" * 50 + "\n\n")
            f.write(plan)
        print(f"📅 Daily plan saved to {filename}")

    async def run(self):
        print("📅 Daily Planner Agent Starting...")
        
        data = self.load_data()
        print(f"👨‍🎓 Planning for: {data['student']['name']}")
        
        plan = await self.create_daily_plan(data)
        self.save_plan(plan)
        
        print("\n📋 Today's Plan:")
        print("=" * 30)
        print(plan)

if __name__ == "__main__":
    import asyncio
    agent = DailyPlannerAgent()
    asyncio.run(agent.run()) 