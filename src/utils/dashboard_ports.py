#!/usr/bin/env python3
"""
Dashboard Port Management Utilities

Centralized port management for multiple Dash dashboards to avoid conflicts.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Any

from utils.paths import config_dir


def load_dashboard_config() -> Dict[str, Any]:
    """Load dashboard port configuration from config file"""
    config_path = config_dir() / "dashboard_ports.json"
    with open(config_path, 'r') as f:
        return json.load(f)


def get_dashboard_port(dashboard_name: str) -> int:
    """Get the assigned port for a specific dashboard"""
    config = load_dashboard_config()
    dashboards = config['dashboard_ports']
    
    if dashboard_name not in dashboards:
        raise ValueError(f"Dashboard '{dashboard_name}' not found in configuration. "
                        f"Available dashboards: {list(dashboards.keys())}")
    
    return dashboards[dashboard_name]['port']


def get_dashboard_host() -> str:
    """Get the configured host for dashboards"""
    config = load_dashboard_config()
    return config['host']


def list_configured_dashboards() -> List[Dict[str, Any]]:
    """List all configured dashboards with their details"""
    config = load_dashboard_config()
    dashboards = []
    
    for name, details in config['dashboard_ports'].items():
        dashboards.append({
            'name': name,
            'port': details['port'],
            'title': details['name'],
            'path': details['path'],
            'description': details['description'],
            'url': f"http://{config['host']}:{details['port']}"
        })
    
    return sorted(dashboards, key=lambda x: x['port'])


def get_next_available_port() -> int:
    """Get the next available port number for a new dashboard"""
    config = load_dashboard_config()
    return config['next_available_port']


def add_new_dashboard(name: str, title: str, path: str, description: str) -> int:
    """Add a new dashboard to the configuration and return assigned port"""
    config = load_dashboard_config()
    
    if name in config['dashboard_ports']:
        raise ValueError(f"Dashboard '{name}' already exists in configuration")
    
    # Get next available port
    new_port = config['next_available_port']
    
    # Add new dashboard
    config['dashboard_ports'][name] = {
        'name': title,
        'port': new_port,
        'path': path,
        'description': description
    }
    
    # Update reserved ports and next available
    config['reserved_ports'].append(new_port)
    config['next_available_port'] = new_port + 1
    
    # Save updated config
    config_path = config_dir() / "dashboard_ports.json"
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    return new_port


def print_dashboard_status():
    """Print status of all configured dashboards"""
    import subprocess
    
    dashboards = list_configured_dashboards()
    print("🧘‍♀️ Dashboard Port Configuration Status\n")
    
    for dashboard in dashboards:
        status = "❌ Not Running"
        try:
            # Check if port is in use
            result = subprocess.run(['lsof', '-ti', f':{dashboard["port"]}'], 
                                  capture_output=True, text=True)
            if result.returncode == 0:
                pid = result.stdout.strip()
                status = f"✅ Running (PID: {pid})"
        except Exception:
            pass
        
        print(f"📊 {dashboard['title']}")
        print(f"   Port: {dashboard['port']}")
        print(f"   URL:  {dashboard['url']}")
        print(f"   Status: {status}")
        print(f"   Path: {dashboard['path']}")
        print()


if __name__ == "__main__":
    print_dashboard_status()
