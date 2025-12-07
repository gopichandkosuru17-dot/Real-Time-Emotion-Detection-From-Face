"""
🧹 Professional Project Cleanup Script
======================================
Safely removes redundant files while preserving all essential functionality.
"""

import os
import shutil

# Files to remove (redundant documentation)
FILES_TO_REMOVE = [
    'QUICKSTART.md',
    'HOW_TO_RUN.md',
    'QUICK_START_PREMIUM.md',
    'PREMIUM_FEATURES.md',
    'PROJECT_STRUCTURE.md',
    'VSCODE_SETUP.md',
    'SETUP_KAGGLE_API.md',
    'PROJECT_CLEANUP.md',
    'CLEANUP_GUIDE.md',
    'FINAL_STRUCTURE.md',
]

def cleanup_project():
    """Remove redundant files."""
    print("="*70)
    print("🧹 Professional Project Cleanup")
    print("="*70)
    print()
    
    removed_count = 0
    not_found_count = 0
    
    for filename in FILES_TO_REMOVE:
        if os.path.exists(filename):
            try:
                os.remove(filename)
                print(f"✅ Removed: {filename}")
                removed_count += 1
            except Exception as e:
                print(f"❌ Error removing {filename}: {e}")
        else:
            print(f"⚠️  Not found: {filename} (already removed or doesn't exist)")
            not_found_count += 1
    
    print()
    print("="*70)
    print(f"✅ Cleanup Complete!")
    print(f"   Removed: {removed_count} files")
    print(f"   Not found: {not_found_count} files")
    print("="*70)
    print()
    print("📋 Next Steps:")
    print("1. Test the project: python test_model.py")
    print("2. Run the application: python emotion_detection.py")
    print("3. Verify all essential files are present")
    print("4. Commit to Git: git add . && git commit -m 'Clean project structure'")
    print("5. Push to GitHub")
    print()
    print("🎉 Your project is now clean and GitHub-ready!")

if __name__ == '__main__':
    # Safety confirmation
    print()
    print("⚠️  This will remove the following redundant documentation files:")
    for f in FILES_TO_REMOVE:
        if os.path.exists(f):
            print(f"   - {f}")
    print()
    response = input("Continue with cleanup? (yes/no): ").strip().lower()
    
    if response in ['yes', 'y']:
        cleanup_project()
    else:
        print("❌ Cleanup cancelled.")
