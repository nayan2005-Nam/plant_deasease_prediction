import sqlite3
import os

DB_PATH = 'instance/database.db'

def fix_db():
    target_db = DB_PATH
    if not os.path.exists(target_db):
        print(f"Database not found at {target_db}")
        # Try root if not in instance
        if os.path.exists('database.db'):
             target_db = 'database.db'
        else:
             return

    print(f"Connecting to {target_db}...")
    conn = sqlite3.connect(target_db)
    cursor = conn.cursor()
    
    # Check if column exists first to avoid error? 
    # Or just try-except the ALTER.
    
    try:
        cursor.execute("ALTER TABLE scan ADD COLUMN user_comments TEXT")
        conn.commit()
        print("Successfully added 'user_comments' column to 'scan' table.")
    except sqlite3.OperationalError as e:
        print(f"Operation failed (maybe column exists?): {e}")
    finally:
        conn.close()

if __name__ == "__main__":
    fix_db()
