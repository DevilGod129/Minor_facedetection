#!/usr/bin/env python3
"""
Web Dashboard for Face Recognition Medication System.
Provides web interface for viewing logs, statistics, and managing medications.
"""

from flask import Flask, render_template, jsonify, request, send_from_directory
from pathlib import Path
from datetime import datetime, timedelta
import sys
import os
import json

# Add utils to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'utils'))
from api_client import MedicationService

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-change-in-production'

# Initialize services
medication_service = MedicationService(source="local")


@app.route('/')
def index():
    """Dashboard home page."""
    return render_template('dashboard.html')


@app.route('/api/stats/today')
def stats_today():
    """Get today's statistics from log files."""
    try:
        log_file = Path('logs') / f"medication_log_{datetime.now().strftime('%Y%m%d')}.txt"
        
        if not log_file.exists():
            return jsonify({'total_recognitions': 0, 'unique_patients': 0})
        
        # Simple parsing of log file
        with open(log_file, 'r', encoding='utf-8') as f:
            content = f.read()
            recognitions = content.count('Patient:')
            patients = set()
            for line in content.split('\n'):
                if line.startswith('Patient:'):
                    patients.add(line.split(':')[1].strip())
        
        return jsonify({
            'total_recognitions': recognitions,
            'unique_patients': len(patients),
            'patients': list(patients)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/stats/weekly')
def stats_weekly():
    """Get weekly statistics from log files."""
    try:
        logs_dir = Path('logs')
        if not logs_dir.exists():
            return jsonify({'total_recognitions': 0, 'unique_patients': 0})
        
        # Get last 7 days of logs
        recognitions = 0
        patients = set()
        
        for i in range(7):
            date = datetime.now() - timedelta(days=i)
            log_file = logs_dir / f"medication_log_{date.strftime('%Y%m%d')}.txt"
            
            if log_file.exists():
                with open(log_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                    recognitions += content.count('Patient:')
                    for line in content.split('\n'):
                        if line.startswith('Patient:'):
                            patients.add(line.split(':')[1].strip())
        
        return jsonify({
            'total_recognitions': recognitions,
            'unique_patients': len(patients),
            'patients': list(patients),
            'days': 7
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/medications')
def list_medications():
    """List all patient medications."""
    try:
        # Load medication database
        db_path = Path('patient_medications.json')
        if not db_path.exists():
            return jsonify({'patients': {}})
        
        with open(db_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            data.pop('_template', None)
        
        return jsonify({'patients': data})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/medications/<patient_name>')
def get_patient_medications(patient_name):
    """Get medications for a specific patient."""
    try:
        meds = medication_service.get_medications(patient_name)
        if meds:
            return jsonify({'patient': patient_name, 'medications': meds})
        else:
            return jsonify({'error': 'Patient not found'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/logs/recent')
def recent_logs():
    """Get recent log entries."""
    try:
        # Get today's log entries
        log_file = Path('logs') / f"medication_log_{datetime.now().strftime('%Y%m%d')}.txt"
        
        if not log_file.exists():
            return jsonify({'entries': []})
        
        # Simple log parsing
        entries = []
        with open(log_file, 'r', encoding='utf-8') as f:
            content = f.read()
            blocks = content.split('='*80)
            
            for block in blocks:
                if 'Patient:' in block:
                    entry = {}
                    for line in block.split('\n'):
                        if line.startswith('Timestamp:'):
                            entry['timestamp'] = line.split(':', 1)[1].strip()
                        elif line.startswith('Patient:'):
                            entry['patient'] = line.split(':', 1)[1].strip()
                        elif line.startswith('Confidence:'):
                            entry['confidence'] = line.split(':', 1)[1].strip()
                    if entry:
                        entries.append(entry)
        
        # Get last 10 entries
        entries = entries[-10:]
        entries.reverse()
        
        return jsonify({'entries': entries})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/captures/recent')
def recent_captures():
    """Get list of recent captured photos."""
    try:
        captures_dir = Path('captures')
        if not captures_dir.exists():
            return jsonify({'captures': []})
        
        # Get all JPG files
        photos = list(captures_dir.glob('*.jpg'))
        photos.sort(key=lambda x: x.stat().st_mtime, reverse=True)
        
        # Get last 20
        recent = []
        for photo in photos[:20]:
            recent.append({
                'filename': photo.name,
                'timestamp': datetime.fromtimestamp(photo.stat().st_mtime).strftime('%Y-%m-%d %H:%M:%S'),
                'size': photo.stat().st_size
            })
        
        return jsonify({'captures': recent})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/captures/<filename>')
def serve_capture(filename):
    """Serve a captured photo."""
    return send_from_directory('captures', filename)


@app.route('/api/system/status')
def system_status():
    """Get system status."""
    status = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'medication_db_exists': Path('patient_medications.json').exists(),
        'logs_dir_exists': Path('logs').exists(),
        'captures_dir_exists': Path('captures').exists(),
        'face_encodings_exist': Path('encodings/face_encodings.pkl').exists()
    }
    
    # Count registered faces
    try:
        import pickle
        encodings_file = Path('encodings/face_encodings.pkl')
        if encodings_file.exists():
            known_names = []
            with open(encodings_file, 'rb') as f:
                while True:
                    try:
                        data = pickle.load(f)
                        known_names.append(data['name'])
                    except EOFError:
                        break
            status['registered_faces'] = len(known_names)
            status['face_names'] = known_names
        else:
            status['registered_faces'] = 0
            status['face_names'] = []
    except Exception:
        status['registered_faces'] = 0
        status['face_names'] = []
    
    # Count patients with medications
    try:
        db_path = Path('patient_medications.json')
        if db_path.exists():
            with open(db_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                data.pop('_template', None)
                status['patients_with_medications'] = len(data)
        else:
            status['patients_with_medications'] = 0
    except Exception:
        status['patients_with_medications'] = 0
    
    return jsonify(status)


if __name__ == '__main__':
    print("\n" + "="*60)
    print("  🏥 Face Recognition Medication Dashboard")
    print("="*60)
    print("\n📡 Starting web server...")
    print(f"   Dashboard will be available at: http://localhost:5000")
    print(f"   Or from other devices: http://<your-ip>:5000")
    print("\n⌨️  Press Ctrl+C to stop the server\n")
    
    app.run(host='0.0.0.0', port=5000, debug=True)
