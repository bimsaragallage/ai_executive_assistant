import json
from datetime import datetime, timedelta
from pathlib import Path
from faker import Faker
import random

fake = Faker()

class FakeDataGenerator:
    def __init__(self, output_dir: str = "./data/fake_data"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.people = [
            {"name": "Mr. Smith", "role": "Manager"},
            {"name": "Ms. Johnson", "role": "VP"},
            {"name": "Mr. Lee", "role": "Client"}
        ]
        
        self.topics = ["AI Strategy", "Q4 Budget", "Product Launch"]
    
    def generate_emails(self, count=100):
        emails = []
        base_date = datetime.now() - timedelta(days=90)
        
        for i in range(count):
            person = random.choice(self.people)
            topic = random.choice(self.topics)
            email = {
                "id": f"email_{i:04d}",
                "from": f"{person['name'].replace(' ', '.').lower()}@company.com",
                "subject": f"{topic} discussion",
                "body": fake.text(200),
                "date": (base_date + timedelta(days=random.randint(0, 90))).isoformat(),
                "topic": topic
            }
            emails.append(email)
        
        return emails
    
    def generate_calendar(self, count=50):
        events = []
        base_date = datetime.now() - timedelta(days=30)
        
        for i in range(count):
            event = {
                "id": f"event_{i:04d}",
                "title": f"Meeting: {random.choice(self.topics)}",
                "start": (base_date + timedelta(days=random.randint(-30, 30))).isoformat(),
                "end": (base_date + timedelta(days=random.randint(-30, 30), hours=1)).isoformat(),
                "attendees": [random.choice(self.people)["name"]]
            }
            events.append(event)
        
        return events
    
    def generate_tasks(self, count=30):
        tasks = []
        for i in range(count):
            task = {
                "id": f"task_{i:04d}",
                "title": f"Complete {random.choice(self.topics)}",
                "status": random.choice(["todo", "in_progress", "completed"]),
                "due_date": (datetime.now() + timedelta(days=random.randint(-7, 14))).isoformat()
            }
            tasks.append(task)
        return tasks
    
    def generate_meetings(self, count=40):
        meetings = []
        for i in range(count):
            meeting = {
                "id": f"note_{i:04d}",
                "meeting_title": f"{random.choice(self.topics)} Discussion",
                "date": (datetime.now() - timedelta(days=random.randint(0, 60))).isoformat(),
                "summary": fake.text(100)
            }
            meetings.append(meeting)
        return meetings
    
    def generate_worklogs(self, count=60):
        logs = []
        for i in range(count):
            log = {
                "id": f"log_{i:04d}",
                "date": (datetime.now() - timedelta(days=random.randint(0, 30))).isoformat(),
                "hours": random.choice([2, 4, 6, 8]),
                "project": random.choice(self.topics),
                "description": fake.text(50)
            }
            logs.append(log)
        return logs
    
    def generate_all(self):
        print("🎲 Generating fake data...")
        
        data = {
            "emails": self.generate_emails(),
            "calendar": self.generate_calendar(),
            "tasks": self.generate_tasks(),
            "meetings": self.generate_meetings(),
            "worklogs": self.generate_worklogs()
        }
        
        for name, items in data.items():
            filepath = self.output_dir / f"{name}.json"
            with open(filepath, 'w') as f:
                json.dump(items, f, indent=2)
            print(f"✅ {name}: {len(items)} items")

if __name__ == "__main__":
    generator = FakeDataGenerator()
    generator.generate_all()