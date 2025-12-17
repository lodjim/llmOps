
import kfp
import os

pipeline_file = "pytorch_training_pipeline.yaml"
# host points to the port-forwarded address
host = "http://localhost:8888"

def submit_pipeline():
    if not os.path.exists(pipeline_file):
        print(f"Error: Pipeline file '{pipeline_file}' not found.")
        return

    print(f"Connecting to KFP Client at {host}...")
    client = kfp.Client(host=host)
    
    print(f"Submitting pipeline: {pipeline_file}")
    try:
        # Create a run from the YAML file
        run = client.create_run_from_pipeline_package(
            pipeline_file=pipeline_file,
            arguments={}, # Use defaults defined in the YAML
            run_name="pytorch-training-manual-submission",
            enable_caching=True
        )
        print(f"Run submitted successfully!")
        print(f"Run ID: {run.run_id}")
        print(f"Run Link: {host}/#/runs/details/{run.run_id}")
        
    except Exception as e:
        print(f"Failed to submit pipeline: {e}")

if __name__ == "__main__":
    submit_pipeline()
