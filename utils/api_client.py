#!/usr/bin/env python3
"""
Medication Service for retrieving patient medication information.
Supports local JSON database and future API integration.
"""

import json
import os
from pathlib import Path
from typing import Optional, Dict, Any, List
from datetime import datetime, time as dt_time


class MedicationService:
    """Service for fetching patient medication information."""
    
    def __init__(self, source="local", config=None):
        """
        Initialize MedicationService.
        
        Args:
            source (str): Data source type - "local" or "api" (future)
            config (dict): Configuration for the data source
        """
        self.source = source
        self.config = config or {}
        
        # In-memory cache for medications
        self._cache = {}
        self._cache_timestamp = None
        self._file_modified_time = None
        
        if source == "local":
            self._init_local_source()
        elif source == "api":
            self._init_api_source()
        else:
            raise ValueError(f"Unsupported source type: {source}")
    
    def _init_local_source(self):
        """Initialize local JSON file source."""
        # Default to patient_medications.json in project root
        if 'database_path' in self.config:
            self.db_path = Path(self.config['database_path'])
        else:
            # Assume this file is in utils/, database is in parent directory
            script_dir = Path(__file__).parent
            self.db_path = script_dir.parent / "patient_medications.json"
        
        if not self.db_path.exists():
            print(f"⚠️  Warning: Medication database not found at {self.db_path}")
            self.medications = {}
        else:
            self._load_local_database()
    
    def _load_local_database(self):
        """Load medication data from local JSON file."""
        try:
            # Check file modification time
            current_mtime = os.path.getmtime(self.db_path)
            
            with open(self.db_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                # Remove template entry if exists
                data.pop("_template", None)
                
                # Migrate old single-medication format to new multi-medication format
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
                
                self.medications = data
                
                # Update cache with all patient medications
                self._cache.clear()
                for patient_name, patient_data in data.items():
                    self._cache[patient_name] = patient_data.get('medications')
                
                # Update timestamps
                self._cache_timestamp = datetime.now()
                self._file_modified_time = current_mtime
                
        except json.JSONDecodeError as e:
            print(f"❌ Error loading medication database: {e}")
            self.medications = {}
            self._cache.clear()
        except Exception as e:
            print(f"❌ Unexpected error loading medication database: {e}")
            self.medications = {}
            self._cache.clear()
    
    def _init_api_source(self):
        """Initialize API source (placeholder for future implementation)."""
        # Future: Initialize HTTP client, validate API endpoint, etc.
        self.api_url = self.config.get('api_url', 'http://localhost:5000/api')
        print(f"🌐 API mode enabled: {self.api_url}")
        # TODO: Implement API client
        raise NotImplementedError("API source not yet implemented. Use source='local' for now.")
    
    def _should_reload_cache(self) -> bool:
        """Check if cache should be invalidated based on file modification time."""
        if not self.db_path.exists():
            return False
        
        try:
            current_mtime = os.path.getmtime(self.db_path)
            # Reload if file was modified since last load
            return self._file_modified_time is None or current_mtime > self._file_modified_time
        except OSError:
            return False
    
    def get_medications(self, patient_name: str) -> Optional[List[Dict[str, Any]]]:
        """
        Get all medications for a patient.
        
        Args:
            patient_name (str): Name of the patient
            
        Returns:
            list: List of medication dictionaries or None if patient not found
            [
                {
                    "pill_name": str,
                    "dosage": str,
                    "times": list of str,
                    "instructions": str (optional)
                },
                ...
            ]
        """
        if self.source == "local":
            return self._get_medications_local(patient_name)
        elif self.source == "api":
            return self._get_medications_api(patient_name)
        else:
            return None
    
    def get_medication(self, patient_name: str) -> Optional[Dict[str, Any]]:
        """
        Get medication information for a patient (backward compatible - returns first medication).
        
        Args:
            patient_name (str): Name of the patient
            
        Returns:
            dict: First medication information or None if not found
        """
        meds = self.get_medications(patient_name)
        return meds[0] if meds else None
    
    def get_current_medication(self, patient_name: str, current_time: datetime = None) -> Optional[Dict[str, Any]]:
        """
        Get the medication that should be taken at or closest to the current time.
        
        Args:
            patient_name (str): Name of the patient
            current_time (datetime): Current time (defaults to now)
            
        Returns:
            dict: Medication closest to current time or None if not found
        """
        meds = self.get_medications(patient_name)
        if not meds:
            return None
        
        if current_time is None:
            current_time = datetime.now()
        
        current_time_only = current_time.time()
        
        # Find medication with closest scheduled time
        closest_med = None
        closest_diff = None
        
        for med in meds:
            for time_str in med['times']:
                try:
                    # Parse time string (HH:MM or H:MM)
                    parts = time_str.split(':')
                    hour, minute = int(parts[0]), int(parts[1])
                    med_time = dt_time(hour, minute)
                    
                    # Calculate time difference in minutes
                    current_minutes = current_time_only.hour * 60 + current_time_only.minute
                    med_minutes = med_time.hour * 60 + med_time.minute
                    diff = abs(current_minutes - med_minutes)
                    
                    if closest_diff is None or diff < closest_diff:
                        closest_diff = diff
                        closest_med = med
                except (ValueError, IndexError):
                    continue
        
        return closest_med
    
    def _get_medications_local(self, patient_name: str) -> Optional[List[Dict[str, Any]]]:
        """Get medications from local JSON database with caching."""
        # Check if cache needs to be reloaded
        if self._should_reload_cache():
            self._load_local_database()
        
        # Return from cache (fast)
        return self._cache.get(patient_name)
    
    def _get_medications_api(self, patient_name: str) -> Optional[List[Dict[str, Any]]]:
        """Get medications from API (placeholder for future implementation)."""
        # Future: Make HTTP request to API
        raise NotImplementedError("API source not yet implemented")
    
    def reload(self):
        """Reload medication database and clear cache (useful for local source)."""
        if self.source == "local" and self.db_path.exists():
            self._cache.clear()
            self._load_local_database()
            print("✅ Medication database reloaded and cache refreshed")
    
    def format_medication_info(self, medication: Dict[str, Any]) -> str:
        """
        Format single medication information for display.
        
        Args:
            medication (dict): Medication data
            
        Returns:
            str: Formatted medication string
        """
        if not medication:
            return "No medication found"
        
        parts = [
            f"Pill: {medication['pill_name']}",
            f"Dosage: {medication['dosage']}",
            f"Times: {', '.join(medication['times'])}"
        ]
        
        if 'instructions' in medication and medication['instructions']:
            parts.append(f"Instructions: {medication['instructions']}")
        
        return " | ".join(parts)
    
    def format_all_medications(self, medications: List[Dict[str, Any]]) -> str:
        """
        Format all medications for a patient.
        
        Args:
            medications (list): List of medication dictionaries
            
        Returns:
            str: Formatted string with all medications
        """
        if not medications:
            return "No medications found"
        
        lines = []
        for i, med in enumerate(medications, 1):
            lines.append(f"{i}. {self.format_medication_info(med)}")
        
        return "\n".join(lines)


# Example usage
if __name__ == "__main__":
    # Test the service
    service = MedicationService(source="local")
    
    # Test getting medications for a patient
    test_name = "Prasun Paudel"
    meds = service.get_medications(test_name)
    
    if meds:
        print(f"All medications for {test_name}:")
        print(service.format_all_medications(meds))
        print(f"\nCurrent medication:")
        current = service.get_current_medication(test_name)
        if current:
            print(service.format_medication_info(current))
    else:
        print(f"No medications found for {test_name}")
