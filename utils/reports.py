#!/usr/bin/env python3
"""
Generate statistical reports from medication logs.
Provides daily/weekly patient visit and medication tracking statistics.
"""

import os
import re
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Tuple
from collections import defaultdict


class MedicationReports:
    """Generate reports from medication logs."""
    
    def __init__(self, log_dir="logs"):
        """
        Initialize report generator.
        
        Args:
            log_dir (str): Path to logs directory
        """
        self.log_dir = Path(log_dir)
        if not self.log_dir.exists():
            raise FileNotFoundError(f"Log directory not found: {log_dir}")
    
    def parse_log_file(self, log_file: Path) -> List[Dict]:
        """
        Parse a medication log file.
        
        Args:
            log_file (Path): Path to log file
            
        Returns:
            list: List of log entries
        """
        entries = []
        
        with open(log_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Split by separator lines
        raw_entries = content.split('=' * 80)
        
        for raw_entry in raw_entries:
            if not raw_entry.strip():
                continue
            
            entry = {}
            
            # Extract timestamp
            timestamp_match = re.search(r'Timestamp: (.+)', raw_entry)
            if timestamp_match:
                entry['timestamp'] = datetime.strptime(timestamp_match.group(1), '%Y-%m-%d %H:%M:%S')
            
            # Extract patient name
            patient_match = re.search(r'Patient: (.+)', raw_entry)
            if patient_match:
                entry['patient'] = patient_match.group(1).strip()
            
            # Extract confidence
            confidence_match = re.search(r'Confidence: ([\d.]+)%', raw_entry)
            if confidence_match:
                entry['confidence'] = float(confidence_match.group(1)) / 100
            
            # Extract medications
            medications = []
            med_pattern = r'(\d+)\. (.+?) - (.+?)\n\s+Times: (.+?)\n'
            for match in re.finditer(med_pattern, raw_entry):
                medications.append({
                    'pill_name': match.group(2).strip(),
                    'dosage': match.group(3).strip(),
                    'times': match.group(4).strip()
                })
            
            if medications:
                entry['medications'] = medications
            
            if 'timestamp' in entry and 'patient' in entry:
                entries.append(entry)
        
        return entries
    
    def get_daily_report(self, date: datetime = None) -> Dict:
        """
        Generate daily report for a specific date.
        
        Args:
            date (datetime): Date for report (defaults to today)
            
        Returns:
            dict: Daily statistics
        """
        if date is None:
            date = datetime.now()
        
        date_str = date.strftime("%Y%m%d")
        log_file = self.log_dir / f"medication_log_{date_str}.txt"
        
        if not log_file.exists():
            return {
                'date': date.strftime("%Y-%m-%d"),
                'total_recognitions': 0,
                'unique_patients': 0,
                'patients': {}
            }
        
        entries = self.parse_log_file(log_file)
        
        # Group by patient
        patient_visits = defaultdict(list)
        for entry in entries:
            patient_visits[entry['patient']].append(entry)
        
        # Calculate statistics
        patients_data = {}
        for patient, visits in patient_visits.items():
            medications = []
            if visits and 'medications' in visits[0]:
                medications = visits[0]['medications']
            
            patients_data[patient] = {
                'visit_count': len(visits),
                'first_visit': min(v['timestamp'] for v in visits).strftime('%H:%M:%S'),
                'last_visit': max(v['timestamp'] for v in visits).strftime('%H:%M:%S'),
                'avg_confidence': sum(v['confidence'] for v in visits) / len(visits),
                'medications': medications
            }
        
        return {
            'date': date.strftime("%Y-%m-%d"),
            'total_recognitions': len(entries),
            'unique_patients': len(patient_visits),
            'patients': patients_data
        }
    
    def get_weekly_report(self, end_date: datetime = None) -> Dict:
        """
        Generate weekly report (last 7 days).
        
        Args:
            end_date (datetime): End date for report (defaults to today)
            
        Returns:
            dict: Weekly statistics
        """
        if end_date is None:
            end_date = datetime.now()
        
        start_date = end_date - timedelta(days=6)
        
        # Collect all entries from the week
        all_entries = []
        daily_stats = []
        
        for i in range(7):
            current_date = start_date + timedelta(days=i)
            date_str = current_date.strftime("%Y%m%d")
            log_file = self.log_dir / f"medication_log_{date_str}.txt"
            
            if log_file.exists():
                entries = self.parse_log_file(log_file)
                all_entries.extend(entries)
                daily_stats.append({
                    'date': current_date.strftime("%Y-%m-%d"),
                    'recognitions': len(entries)
                })
            else:
                daily_stats.append({
                    'date': current_date.strftime("%Y-%m-%d"),
                    'recognitions': 0
                })
        
        # Group by patient for the week
        patient_visits = defaultdict(list)
        for entry in all_entries:
            patient_visits[entry['patient']].append(entry)
        
        # Calculate patient statistics
        patients_data = {}
        for patient, visits in patient_visits.items():
            visit_dates = set(v['timestamp'].date() for v in visits)
            
            patients_data[patient] = {
                'total_visits': len(visits),
                'days_active': len(visit_dates),
                'avg_confidence': sum(v['confidence'] for v in visits) / len(visits)
            }
        
        return {
            'period': f"{start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}",
            'total_recognitions': len(all_entries),
            'unique_patients': len(patient_visits),
            'daily_breakdown': daily_stats,
            'patients': patients_data
        }
    
    def print_daily_report(self, date: datetime = None):
        """Print formatted daily report."""
        report = self.get_daily_report(date)
        
        print("\n" + "="*60)
        print(f"  Daily Medication Report - {report['date']}")
        print("="*60)
        print(f"\nTotal Recognitions: {report['total_recognitions']}")
        print(f"Unique Patients: {report['unique_patients']}")
        
        if report['patients']:
            print("\n" + "-"*60)
            print("Patient Details:")
            print("-"*60)
            
            for patient, data in report['patients'].items():
                print(f"\n👤 {patient}")
                print(f"   Visits: {data['visit_count']}")
                print(f"   First Visit: {data['first_visit']}")
                print(f"   Last Visit: {data['last_visit']}")
                print(f"   Avg Confidence: {data['avg_confidence']:.1%}")
                
                if data['medications']:
                    print(f"   Medications:")
                    for i, med in enumerate(data['medications'], 1):
                        print(f"     {i}. {med['pill_name']} - {med['dosage']}")
                        print(f"        Times: {med['times']}")
        else:
            print("\nNo patient data for this date.")
        
        print("\n" + "="*60 + "\n")
    
    def print_weekly_report(self, end_date: datetime = None):
        """Print formatted weekly report."""
        report = self.get_weekly_report(end_date)
        
        print("\n" + "="*60)
        print(f"  Weekly Medication Report")
        print(f"  {report['period']}")
        print("="*60)
        print(f"\nTotal Recognitions: {report['total_recognitions']}")
        print(f"Unique Patients: {report['unique_patients']}")
        
        print("\n" + "-"*60)
        print("Daily Breakdown:")
        print("-"*60)
        for day in report['daily_breakdown']:
            bar_length = min(day['recognitions'], 50)
            bar = '█' * bar_length
            print(f"{day['date']}: {bar} ({day['recognitions']})")
        
        if report['patients']:
            print("\n" + "-"*60)
            print("Patient Summary:")
            print("-"*60)
            
            for patient, data in sorted(report['patients'].items(), 
                                       key=lambda x: x[1]['total_visits'], 
                                       reverse=True):
                print(f"\n👤 {patient}")
                print(f"   Total Visits: {data['total_visits']}")
                print(f"   Days Active: {data['days_active']}/7")
                print(f"   Avg Confidence: {data['avg_confidence']:.1%}")
        
        print("\n" + "="*60 + "\n")
    
    def export_to_csv(self, output_file: str, date: datetime = None):
        """
        Export daily report to CSV file.
        
        Args:
            output_file (str): Output CSV file path
            date (datetime): Date for report (defaults to today)
        """
        import csv
        
        report = self.get_daily_report(date)
        
        with open(output_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Patient', 'Visit Count', 'First Visit', 'Last Visit', 'Avg Confidence', 'Medications'])
            
            for patient, data in report['patients'].items():
                meds_str = '; '.join([f"{m['pill_name']} ({m['dosage']})" for m in data['medications']])
                writer.writerow([
                    patient,
                    data['visit_count'],
                    data['first_visit'],
                    data['last_visit'],
                    f"{data['avg_confidence']:.1%}",
                    meds_str
                ])
        
        print(f"✅ Report exported to: {output_file}")


# CLI Interface
if __name__ == "__main__":
    import sys
    
    try:
        reports = MedicationReports()
        
        if len(sys.argv) > 1:
            if sys.argv[1] == '--daily':
                if len(sys.argv) > 2:
                    # Custom date
                    date = datetime.strptime(sys.argv[2], '%Y-%m-%d')
                    reports.print_daily_report(date)
                else:
                    reports.print_daily_report()
            
            elif sys.argv[1] == '--weekly':
                reports.print_weekly_report()
            
            elif sys.argv[1] == '--export':
                if len(sys.argv) > 2:
                    output_file = sys.argv[2]
                else:
                    today = datetime.now().strftime('%Y%m%d')
                    output_file = f"report_{today}.csv"
                reports.export_to_csv(output_file)
            
            else:
                print("Usage:")
                print("  python reports.py --daily [YYYY-MM-DD]")
                print("  python reports.py --weekly")
                print("  python reports.py --export [output.csv]")
        else:
            # Default: show today's report
            reports.print_daily_report()
    
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
