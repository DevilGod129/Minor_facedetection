"""
Configuration loader for face recognition system.
Automatically detects hardware and loads appropriate settings.
"""

import json
import platform
import os
from pathlib import Path
from typing import Dict, Any


class ConfigLoader:
    """Loads and manages configuration settings for the face recognition system."""
    
    def __init__(self, config_path: str = None):
        """
        Initialize configuration loader.
        
        Args:
            config_path: Path to configuration file. If None, uses default path.
        """
        if config_path is None:
            config_path = Path(__file__).parent / "pi_settings.json"
        else:
            config_path = Path(config_path)
            
        self.config_path = config_path
        self.config = self._load_config()
        self.active_profile = self._detect_or_load_profile()
        
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from JSON file."""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"Warning: Config file not found at {self.config_path}")
            return self._get_default_config()
        except json.JSONDecodeError as e:
            print(f"Error parsing config file: {e}")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Return default configuration if file not found."""
        return {
            "profiles": {
                "desktop": {
                    "camera": {"width": 640, "height": 480, "fps": 30, "buffer_size": 3},
                    "performance": {"frame_skip_rate": 1, "enable_gui": True},
                    "registration": {"max_samples": 100, "min_face_size": 150},
                    "matching": {"confidence_threshold": 0.50}
                }
            },
            "active_profile": "desktop"
        }
    
    def _detect_or_load_profile(self) -> str:
        """
        Detect hardware platform and select appropriate profile.
        Can be overridden by active_profile in config file.
        """
        # Check if profile is explicitly set in config
        if "active_profile" in self.config:
            profile = self.config["active_profile"]
            if profile in self.config.get("profiles", {}):
                print(f"Using configured profile: {profile}")
                return profile
        
        # Auto-detect platform
        system = platform.system()
        machine = platform.machine()
        
        # Check if running on Raspberry Pi
        if system == "Linux" and self._is_raspberry_pi():
            model = self._get_pi_model()
            if "Pi 3" in model or "Pi Zero" in model:
                print("Detected: Raspberry Pi 3B - Using optimized profile")
                return "raspberry_pi_3b"
            elif "Pi 4" in model or "Pi 5" in model:
                print("Detected: Raspberry Pi 4/5 - Using enhanced profile")
                return "raspberry_pi_4"
        
        # Default to desktop profile
        print("Using desktop profile")
        return "desktop"
    
    def _is_raspberry_pi(self) -> bool:
        """Check if running on Raspberry Pi."""
        try:
            with open("/proc/cpuinfo", "r") as f:
                content = f.read()
                return "Raspberry Pi" in content or "BCM" in content
        except FileNotFoundError:
            return False
    
    def _get_pi_model(self) -> str:
        """Get Raspberry Pi model information."""
        try:
            with open("/proc/device-tree/model", "r") as f:
                return f.read().strip()
        except FileNotFoundError:
            return "Unknown Pi Model"
    
    def get(self, section: str, key: str = None, default=None):
        """
        Get configuration value.
        
        Args:
            section: Configuration section (e.g., 'camera', 'performance')
            key: Specific key within section (optional)
            default: Default value if not found
            
        Returns:
            Configuration value or default
        """
        profile = self.config.get("profiles", {}).get(self.active_profile, {})
        
        if section not in profile:
            return default
            
        if key is None:
            return profile.get(section, default)
        
        return profile.get(section, {}).get(key, default)
    
    def get_all(self) -> Dict[str, Any]:
        """Get all configuration for active profile."""
        return self.config.get("profiles", {}).get(self.active_profile, {})
    
    def set_profile(self, profile_name: str) -> bool:
        """
        Switch to a different profile.
        
        Args:
            profile_name: Name of profile to activate
            
        Returns:
            True if successful, False otherwise
        """
        if profile_name in self.config.get("profiles", {}):
            self.active_profile = profile_name
            print(f"Switched to profile: {profile_name}")
            return True
        else:
            print(f"Profile '{profile_name}' not found")
            return False
    
    def print_current_config(self):
        """Print current active configuration."""
        print(f"\n=== Active Profile: {self.active_profile} ===")
        profile = self.get_all()
        for section, settings in profile.items():
            print(f"\n[{section.upper()}]")
            if isinstance(settings, dict):
                for key, value in settings.items():
                    print(f"  {key}: {value}")
            else:
                print(f"  {settings}")


# Global configuration instance
_config_instance = None


def get_config() -> ConfigLoader:
    """Get global configuration instance (singleton pattern)."""
    global _config_instance
    if _config_instance is None:
        _config_instance = ConfigLoader()
    return _config_instance


def reload_config():
    """Reload configuration from file."""
    global _config_instance
    _config_instance = ConfigLoader()
    return _config_instance


if __name__ == "__main__":
    # Test configuration loader
    config = ConfigLoader()
    config.print_current_config()
