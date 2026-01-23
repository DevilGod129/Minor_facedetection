"""
Automatic data cleanup and maintenance.
Deletes old captures, archives logs, manages storage.
"""

import os
import shutil
import gzip
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List


class DataCleanup:
    """Manage data storage and cleanup."""
    
    def __init__(self, captures_dir: str = "captures", logs_dir: str = "logs",
                 days_to_keep_captures: int = 30, days_to_keep_logs: int = 90):
        """
        Initialize cleanup manager.
        
        Args:
            captures_dir: Directory containing captured photos
            logs_dir: Directory containing log files
            days_to_keep_captures: Delete captures older than this
            days_to_keep_logs: Delete logs older than this
        """
        self.captures_dir = Path(captures_dir)
        self.logs_dir = Path(logs_dir)
        self.days_to_keep_captures = days_to_keep_captures
        self.days_to_keep_logs = days_to_keep_logs
        self.archive_dir = Path("archives")
        
        self.archive_dir.mkdir(exist_ok=True)
    
    def cleanup_old_captures(self, dry_run: bool = False) -> Dict:
        """
        Delete captured photos older than threshold.
        
        Args:
            dry_run: If True, don't actually delete, just report
            
        Returns:
            Summary of deleted files
        """
        if not self.captures_dir.exists():
            return {"deleted": 0, "freed_bytes": 0}
        
        cutoff_time = datetime.now() - timedelta(days=self.days_to_keep_captures)
        deleted_count = 0
        freed_bytes = 0
        
        for img_file in self.captures_dir.glob("*.jpg"):
            file_mtime = datetime.fromtimestamp(img_file.stat().st_mtime)
            
            if file_mtime < cutoff_time:
                freed_bytes += img_file.stat().st_size
                
                if not dry_run:
                    img_file.unlink()
                    print(f"  🗑️  Deleted: {img_file.name}")
                
                deleted_count += 1
        
        return {
            "deleted": deleted_count,
            "freed_bytes": freed_bytes,
            "freed_mb": freed_bytes / (1024 * 1024)
        }
    
    def archive_old_logs(self, dry_run: bool = False) -> Dict:
        """
        Compress and archive old log files.
        
        Args:
            dry_run: If True, don't actually archive, just report
            
        Returns:
            Summary of archived files
        """
        if not self.logs_dir.exists():
            return {"archived": 0, "compressed_bytes": 0}
        
        cutoff_time = datetime.now() - timedelta(days=self.days_to_keep_logs)
        archived_count = 0
        original_bytes = 0
        compressed_bytes = 0
        
        for log_file in self.logs_dir.glob("*.txt"):
            file_mtime = datetime.fromtimestamp(log_file.stat().st_mtime)
            
            if file_mtime < cutoff_time:
                original_bytes += log_file.stat().st_size
                
                if not dry_run:
                    # Compress and move to archive
                    archive_path = self.archive_dir / f"{log_file.name}.gz"
                    
                    with open(log_file, 'rb') as f_in:
                        with gzip.open(archive_path, 'wb') as f_out:
                            f_out.write(f_in.read())
                    
                    compressed_bytes += archive_path.stat().st_size
                    log_file.unlink()
                    print(f"  📦 Archived: {log_file.name} → {archive_path.name}")
                else:
                    # Simulate compression ratio
                    compressed_bytes += int(log_file.stat().st_size * 0.3)
                
                archived_count += 1
        
        return {
            "archived": archived_count,
            "original_bytes": original_bytes,
            "compressed_bytes": compressed_bytes,
            "compression_ratio": compressed_bytes / max(original_bytes, 1)
        }
    
    def cleanup_empty_folders(self, dry_run: bool = False) -> int:
        """Remove empty subdirectories."""
        removed = 0
        
        for folder in [self.captures_dir, self.logs_dir]:
            if not folder.exists():
                continue
            
            for item in folder.rglob("*"):
                if item.is_dir() and not any(item.iterdir()):
                    if not dry_run:
                        item.rmdir()
                        print(f"  🗑️  Removed empty folder: {item}")
                    removed += 1
        
        return removed
    
    def get_storage_stats(self) -> Dict:
        """Get current storage usage."""
        stats = {
            "captures_count": 0,
            "captures_size_mb": 0,
            "logs_count": 0,
            "logs_size_mb": 0,
            "archives_count": 0,
            "archives_size_mb": 0
        }
        
        if self.captures_dir.exists():
            for f in self.captures_dir.glob("*.jpg"):
                stats["captures_count"] += 1
                stats["captures_size_mb"] += f.stat().st_size / (1024 * 1024)
        
        if self.logs_dir.exists():
            for f in self.logs_dir.glob("*.txt"):
                stats["logs_count"] += 1
                stats["logs_size_mb"] += f.stat().st_size / (1024 * 1024)
        
        if self.archive_dir.exists():
            for f in self.archive_dir.glob("*"):
                stats["archives_count"] += 1
                stats["archives_size_mb"] += f.stat().st_size / (1024 * 1024)
        
        stats["total_size_mb"] = (stats["captures_size_mb"] + 
                                 stats["logs_size_mb"] + 
                                 stats["archives_size_mb"])
        
        return stats
    
    def print_report(self):
        """Print cleanup report."""
        print("\n📊 Storage Report")
        stats = self.get_storage_stats()
        
        print(f"  Captures: {stats['captures_count']} files ({stats['captures_size_mb']:.1f} MB)")
        print(f"  Logs: {stats['logs_count']} files ({stats['logs_size_mb']:.1f} MB)")
        print(f"  Archives: {stats['archives_count']} files ({stats['archives_size_mb']:.1f} MB)")
        print(f"  Total: {stats['total_size_mb']:.1f} MB")
    
    def run_cleanup(self, dry_run: bool = False) -> Dict:
        """Run full cleanup cycle."""
        print(f"\n🧹 Running Cleanup ({'DRY RUN' if dry_run else 'LIVE'})...")
        
        captures_result = self.cleanup_old_captures(dry_run)
        logs_result = self.archive_old_logs(dry_run)
        empty_folders = self.cleanup_empty_folders(dry_run)
        
        print(f"\n✅ Cleanup Complete:")
        print(f"  Deleted {captures_result['deleted']} captures ({captures_result['freed_mb']:.1f} MB)")
        print(f"  Archived {logs_result['archived']} logs ({logs_result['compressed_bytes'] / (1024*1024):.1f} MB)")
        print(f"  Removed {empty_folders} empty folders")
        
        self.print_report()
        
        return {
            "captures": captures_result,
            "logs": logs_result,
            "empty_folders": empty_folders
        }


# Example usage
if __name__ == "__main__":
    cleanup = DataCleanup()
    
    # Show current storage
    cleanup.print_report()
    
    # Dry run to see what would be deleted
    print("\n(Dry run - nothing will be deleted)")
    cleanup.run_cleanup(dry_run=True)
