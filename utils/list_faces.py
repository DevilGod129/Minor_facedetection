import pickle
import os
import sys

# Get correct path to encodings (parent directory)
encodings_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), "encodings", "face_encodings.pkl")

if not os.path.exists(encodings_file):
    print("No registered faces found.")
    print("Run register_face.py to add people.")
    sys.exit(0)

print("=" * 50)
print("REGISTERED FACES DATABASE")
print("=" * 50)

people = []
try:
    with open(encodings_file, "rb") as f:
        while True:
            try:
                data = pickle.load(f)
                people.append(data)
            except EOFError:
                break
except Exception as e:
    print(f"Error reading database: {e}")
    sys.exit(1)

if not people:
    print("Database is empty.")
else:
    print(f"\nTotal registered: {len(people)} person(s)\n")
    
    for idx, person in enumerate(people, 1):
        name = person.get("name", "Unknown")
        faces = person.get("faces", [])
        print(f"{idx}. {name}")
        print(f"   Samples: {len(faces)}")
        print()

print("=" * 50)
print(f"\nDatabase location: {os.path.abspath(encodings_file)}")
