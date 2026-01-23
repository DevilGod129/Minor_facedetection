#!/usr/bin/env python3
"""
Add or update patient medication information.
This script provides an easy interface to add medications without manual JSON editing.
Supports multiple medications per patient.
"""

import json
import os
import sys
from pathlib import Path

# Get the project root directory
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent
MEDICATION_DB = PROJECT_ROOT / "patient_medications.json"


def load_medications():
    """Load existing medication database."""
    if not MEDICATION_DB.exists():
        return {}
    
    try:
        with open(MEDICATION_DB, 'r', encoding='utf-8') as f:
            data = json.load(f)
            # Remove template entry if exists
            data.pop("_template", None)
            
            # Migrate old format to new format if needed
            for patient_name, patient_data in data.items():
                if 'medications' not in patient_data and 'pill_name' in patient_data:
                    # Old format: convert to new format
                    data[patient_name] = {
                        'medications': [{
                            'pill_name': patient_data['pill_name'],
                            'dosage': patient_data['dosage'],
                            'times': patient_data['times'],
                            'instructions': patient_data.get('instructions', '')
                        }]
                    }
            
            return data
    except json.JSONDecodeError:
        print(f"Error: {MEDICATION_DB} is corrupted. Creating backup...")
        backup_path = MEDICATION_DB.with_suffix('.json.bak')
        MEDICATION_DB.rename(backup_path)
        return {}


def save_medications(medications):
    """Save medication database to JSON file."""
    # Ensure directory exists
    MEDICATION_DB.parent.mkdir(parents=True, exist_ok=True)
    
    with open(MEDICATION_DB, 'w', encoding='utf-8') as f:
        json.dump(medications, f, indent=2, ensure_ascii=False)


def validate_time_format(time_str):
    """Validate time format (HH:MM or H:MM)."""
    try:
        parts = time_str.split(':')
        if len(parts) != 2:
            return False
        hour, minute = int(parts[0]), int(parts[1])
        return 0 <= hour <= 23 and 0 <= minute <= 59
    except ValueError:
        return False


def add_medication_interactive():
    """Interactive mode to add medication."""
    print("\n" + "="*50)
    print("  Add Patient Medication")
    print("="*50 + "\n")
    
    # Get patient name
    patient_name = input("Enter patient name: ").strip()
    if not patient_name:
        print("❌ Patient name cannot be empty!")
        return False
    
    # Get pill name
    pill_name = input("Enter pill/medication name: ").strip()
    if not pill_name:
        print("❌ Medication name cannot be empty!")
        return False
    
    # Get dosage
    dosage = input("Enter dosage (e.g., 500mg, 1 tablet): ").strip()
    if not dosage:
        print("❌ Dosage cannot be empty!")
        return False
    
    # Get medication times
    times_input = input("Enter medication times (comma-separated HH:MM, e.g., 08:00,14:00,20:00): ").strip()
    if not times_input:
        print("❌ Medication times cannot be empty!")
        return False
    
    # Parse and validate times
    times = [t.strip() for t in times_input.split(',')]
    invalid_times = [t for t in times if not validate_time_format(t)]
    
    if invalid_times:
        print(f"❌ Invalid time format: {', '.join(invalid_times)}")
        print("   Times must be in HH:MM format (e.g., 08:00)")
        return False
    
    # Get instructions (optional)
    instructions = input("Enter special instructions (optional, press Enter to skip): ").strip()
    
    # Load existing medications
    medications = load_medications()
    
    # Create medication entry
    medication_data = {
        "pill_name": pill_name,
        "dosage": dosage,
        "times": times
    }
    
    if instructions:
        medication_data["instructions"] = instructions
    
    # Initialize patient if new
    if patient_name not in medications:
        medications[patient_name] = {"medications": []}
    
    # Add medication to patient's list
    medications[patient_name]["medications"].append(medication_data)
    
    # Save to database
    save_medications(medications)
    
    print(f"\n✅ Medication added successfully for '{patient_name}'!")
    print(f"   Pill: {pill_name}")
    print(f"   Dosage: {dosage}")
    print(f"   Times: {', '.join(times)}")
    if instructions:
        print(f"   Instructions: {instructions}")
    print(f"\n   Total medications for {patient_name}: {len(medications[patient_name]['medications'])}")
    
    return True


def list_medications():
    """List all patient medications."""
    medications = load_medications()
    
    if not medications:
        print("\n📋 No medications in database.")
        return
    
    print("\n" + "="*50)
    print("  Current Patient Medications")
    print("="*50 + "\n")
    
    for patient_name, patient_data in medications.items():
        print(f"👤 {patient_name}")
        meds = patient_data.get('medications', [])
        for i, med_data in enumerate(meds, 1):
            print(f"   {i}. Pill: {med_data['pill_name']}")
            print(f"      Dosage: {med_data['dosage']}")
            print(f"      Times: {', '.join(med_data['times'])}")
            if 'instructions' in med_data and med_data['instructions']:
                print(f"      Instructions: {med_data['instructions']}")
        print(f"   Total: {len(meds)} medication(s)\n")


def delete_medication():
    """Delete a patient's medication."""
    medications = load_medications()
    
    if not medications:
        print("\n❌ No medications in database.")
        return
    
    print("\nCurrent patients:")
    for i, patient_name in enumerate(medications.keys(), 1):
        med_count = len(medications[patient_name].get('medications', []))
        print(f"  {i}. {patient_name} ({med_count} medication(s))")
    
    patient_name = input("\nEnter patient name: ").strip()
    
    if patient_name not in medications:
        print(f"❌ Patient '{patient_name}' not found in database.")
        return
    
    meds = medications[patient_name].get('medications', [])
    
    if not meds:
        print(f"❌ No medications found for '{patient_name}'.")
        return
    
    if len(meds) == 1:
        confirm = input(f"⚠️  Delete the only medication for '{patient_name}'? (yes/no): ").strip().lower()
        if confirm in ['yes', 'y']:
            del medications[patient_name]
            save_medications(medications)
            print(f"✅ All medications deleted for '{patient_name}'.")
        else:
            print("❌ Operation cancelled.")
        return
    
    # Multiple medications - show list
    print(f"\nMedications for {patient_name}:")
    for i, med in enumerate(meds, 1):
        print(f"  {i}. {med['pill_name']} - {med['dosage']} at {', '.join(med['times'])}")
    
    print(f"  {len(meds) + 1}. Delete ALL medications")
    
    try:
        choice = int(input("\nEnter medication number to delete: ").strip())
        
        if choice == len(meds) + 1:
            confirm = input(f"⚠️  Delete ALL medications for '{patient_name}'? (yes/no): ").strip().lower()
            if confirm in ['yes', 'y']:
                del medications[patient_name]
                save_medications(medications)
                print(f"✅ All medications deleted for '{patient_name}'.")
            else:
                print("❌ Operation cancelled.")
        elif 1 <= choice <= len(meds):
            deleted_med = meds.pop(choice - 1)
            save_medications(medications)
            print(f"✅ Deleted: {deleted_med['pill_name']} for '{patient_name}'.")
            print(f"   Remaining medications: {len(meds)}")
        else:
            print("❌ Invalid choice!")
    except ValueError:
        print("❌ Invalid input!")


def main():
    """Main function."""
    if len(sys.argv) > 1 and sys.argv[1] == '--list':
        list_medications()
        return
    
    if len(sys.argv) > 1 and sys.argv[1] == '--delete':
        delete_medication()
        return
    
    print("\n🏥 Patient Medication Manager")
    print("\nOptions:")
    print("  1. Add medication (to existing or new patient)")
    print("  2. List all medications")
    print("  3. Delete medication")
    print("  4. Exit")
    
    choice = input("\nEnter choice (1-4): ").strip()
    
    if choice == '1':
        add_medication_interactive()
    elif choice == '2':
        list_medications()
    elif choice == '3':
        delete_medication()
    elif choice == '4':
        print("Goodbye!")
    else:
        print("❌ Invalid choice!")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n❌ Operation cancelled by user.")
        sys.exit(0)
