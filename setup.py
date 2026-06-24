"""
CrowdSense AI - Setup and Installation Script
Run this script once to initialize directories, databases, and download required models.
"""
import os
import sys

def setup():
    print("🚀 Initializing CrowdSense Setup...")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 1. Create Directories
    saved_faces = os.path.join(base_dir, "saved_faces")
    if not os.path.exists(saved_faces):
        os.makedirs(saved_faces)
        print(f"✅ Created directory: {saved_faces}")
    else:
        print(f"✔️ Directory exists: {saved_faces}")
        
    # 2. Database Initialization
    print(f"⚙️ Initializing SQLite Database...")
    try:
        import database
        database.init_db()
        print("✅ Database initialized successfully.")
    except Exception as e:
        print(f"❌ Failed to initialize database: {e}")
    
    # 3. Download Models
    try:
        print("📦 Downloading Core AI Model Weights (this may take a moment)...")
        from ultralytics import YOLO
        
        # Download standard YOLOv8n
        YOLO('yolov8n.pt')
        print("✅ Downloaded/Verified yolov8n.pt")
        
        # Warning for custom mask model
        mask_path = os.path.join(base_dir, "mask_yolov8n.pt")
        if not os.path.exists(mask_path):
            print("⚠️ NOTE: 'mask_yolov8n.pt' not found. You will need to place a custom mask model here if you wish to use Mask Detection.")
        else:
            print("✅ Verified mask_yolov8n.pt")
            
    except ImportError:
        print("❌ Ultralytics is not installed. Please run: pip install -r requirements.txt")
    except Exception as e:
        print(f"⚠️ Model download encountered an issue: {e}")

    print("\n🎉 Setup Complete!")
    print("To start the tracking pipeline:")
    print("  python main.py")
    print("To launch the live dashboard interface:")
    print("  streamlit run dashboard.py")

if __name__ == "__main__":
    setup()
