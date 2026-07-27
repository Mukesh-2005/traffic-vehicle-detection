"""
Utility functions for data preparation
"""

import os
from pathlib import Path
from collections import defaultdict


def verify_dataset_structure(data_dir):
    """
    Verify dataset has correct structure
    
    Args:
        data_dir: Path to dataset root
    """
    print("Verifying dataset structure...")
    print("=" * 60)
    
    for split in ['train', 'valid', 'test']:
        images_path = Path(data_dir) / split / 'images'
        labels_path = Path(data_dir) / split / 'labels'
        
        if not images_path.exists() or not labels_path.exists():
            print(f"❌ {split} folder missing!")
            continue
        
        img_count = len(list(images_path.glob("*")))
        lbl_count = len(list(labels_path.glob("*.txt")))
        
        print(f"\n{split.upper()}:")
        print(f"  Images: {img_count}")
        print(f"  Labels: {lbl_count}")
        
        if img_count == lbl_count:
            print(f"  ✓ OK")
        else:
            print(f"  ❌ MISMATCH!")


def get_class_distribution(labels_dir):
    """
    Get class distribution in dataset
    
    Args:
        labels_dir: Path to labels folder
        
    Returns:
        Dict with class counts
    """
    class_counts = defaultdict(int)
    
    for label_file in Path(labels_dir).glob("*.txt"):
        with open(label_file) as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    class_id = int(parts[0])
                    class_counts[class_id] += 1
    
    return dict(class_counts)


def print_dataset_summary(data_dir, class_names=None):
    """
    Print complete dataset summary
    
    Args:
        data_dir: Path to dataset
        class_names: Dict of class IDs to names
    """
    if class_names is None:
        class_names = {
            0: 'car', 1: 'bus', 2: 'truck',
            3: 'motorcycle', 4: 'auto_rickshaw'
        }
    
    print("\nDATASET SUMMARY")
    print("=" * 60)
    
    for split in ['train', 'valid', 'test']:
        labels_path = Path(data_dir) / split / 'labels'
        
        if not labels_path.exists():
            continue
        
        class_dist = get_class_distribution(str(labels_path))
        total = sum(class_dist.values())
        
        print(f"\n{split.upper()}:")
        print(f"  Total instances: {total}")
        
        for cls_id in sorted(class_names.keys()):
            count = class_dist.get(cls_id, 0)
            pct = (count / total * 100) if total > 0 else 0
            print(f"    {class_names[cls_id]:20s}: {count:4d} ({pct:5.1f}%)")


if __name__ == "__main__":
    # Example: verify dataset
    # verify_dataset_structure("data/")
    # print_dataset_summary("data/")
    pass