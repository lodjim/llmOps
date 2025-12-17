import kfp
import sys
import time

# Configuration
HOST = "http://localhost:8888"
RUN_ID = sys.argv[1] if len(sys.argv) > 1 else "ac33bed7-5a4a-4cb2-a071-56154ee4709b"

def monitor_run():
    print(f"Connecting to KFP at {HOST}...")
    client = kfp.Client(host=HOST)
    
    print(f"Fetching run details for ID: {RUN_ID}")
    try:
        run = client.get_run(RUN_ID)
        print("\n=== Run Details ===")
        print(f"Run ID: {run.run_id}")
        print(f"Created At: {run.created_at}")
        
        # State/Status
        state = getattr(run, "state", None) or getattr(run, "status", "Unknown")
        print(f"State: {state}")
        
        print("\n=== Link ===")
        print(f"{HOST}/#/runs/details/{RUN_ID}")
        
    except Exception as e:
        print(f"Error fetching run: {e}")
        # helping debug
        try:
            print(f"Run object keys: {run.__dict__.keys()}")
        except:
            pass

if __name__ == "__main__":
    monitor_run()
