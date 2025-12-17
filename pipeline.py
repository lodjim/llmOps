import kfp
from kfp import dsl
from kfp.dsl import component

@component(
    packages_to_install=["kubeflow-training", "torch", "torchvision"],
    base_image="python:3.9"
)
def submit_training_job(
    pvc_name: str,
    model_export_path: str,
    num_nodes: int = 4,
    cpu_per_node: str = "3",
    memory_per_node: str = "2Gi",
    gpu_per_node: int = 0,
) -> str:
    from kubeflow.training import TrainingClient
    from kubernetes.client import V1PersistentVolumeClaimVolumeSource, V1Volume, V1VolumeMount
    import time
    import os
    
    def train_func():
        import os
        import torch
        from torch import nn
        import torch.nn.functional as F
        from torchvision import datasets, transforms
        import torch.distributed as dist
        from torch.utils.data import DataLoader, DistributedSampler

        model_path = os.getenv("MODEL_EXPORT_PATH", "/mnt/workspace/model.pth")
        
        if torch.cuda.is_available():
            device, backend = "cuda", "nccl"
        else:
            device, backend = "cpu", "gloo"
            
        dist.init_process_group(backend=backend)
        local_rank = int(os.getenv("LOCAL_RANK", 0))
        
        print(
            "Distributed Training with WORLD_SIZE: {}, RANK: {}, LOCAL_RANK: {}.".format(
                dist.get_world_size(),
                dist.get_rank(),
                local_rank,
            )
        )

        class Net(nn.Module):
            def __init__(self):
                super(Net, self).__init__()
                self.conv1 = nn.Conv2d(1, 20, 5, 1)
                self.conv2 = nn.Conv2d(20, 50, 5, 1)
                self.fc1 = nn.Linear(4 * 4 * 50, 500)
                self.fc2 = nn.Linear(500, 10)

            def forward(self, x):
                x = F.relu(self.conv1(x))
                x = F.max_pool2d(x, 2, 2)
                x = F.relu(self.conv2(x))
                x = F.max_pool2d(x, 2, 2)
                x = x.view(-1, 4 * 4 * 50)
                x = F.relu(self.fc1(x))
                x = self.fc2(x)
                return F.log_softmax(x, dim=1)

        device_obj = torch.device(f"{device}:{local_rank}")
        model = nn.parallel.DistributedDataParallel(Net().to(device_obj))
        model.train()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)

        if local_rank == 0:
            dataset = datasets.FashionMNIST(
                "./data",
                train=True,
                download=True,
                transform=transforms.Compose([transforms.ToTensor()]),
            )
        dist.barrier()
        dataset = datasets.FashionMNIST(
            "./data",
            train=True,
            download=False,
            transform=transforms.Compose([transforms.ToTensor()]),
        )
        train_loader = DataLoader(
            dataset,
            batch_size=100,
            sampler=DistributedSampler(dataset),
        )

        for epoch in range(3):
            for batch_idx, (inputs, labels) in enumerate(train_loader):
                inputs, labels = inputs.to(device_obj), labels.to(device_obj)
                outputs = model(inputs)
                loss = F.nll_loss(outputs, labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if batch_idx % 10 == 0 and dist.get_rank() == 0:
                    print(
                        "Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}".format(
                            epoch,
                            batch_idx * len(inputs),
                            len(train_loader.dataset),
                            100.0 * batch_idx / len(train_loader),
                            loss.item(),
                        )
                    )
        
        dist.barrier()
        if dist.get_rank() == 0:
            print(f"Saving model to {model_path}")
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            torch.save(model.module.state_dict(), model_path)
            print("Model saved successfully")
        dist.destroy_process_group()

    print("Submitting Training Job...")
    
    client = TrainingClient()
    
    resources = {
        "cpu": cpu_per_node,
        "memory": memory_per_node,
    }
    if gpu_per_node > 0:
        resources["nvidia.com/gpu"] = str(gpu_per_node)

    job_name = client.create_job(
        name="pytorch-training",
        train_func=train_func,
        num_workers=num_nodes,
        resources_per_worker=resources,
        # Note: PVC mounting would require additional configuration
        # through the job spec or cluster-level defaults
    )
    
    print(f"Job {job_name} submitted. Waiting for completion...")
    client.wait_for_job_success(job_name, timeout=3600)
    
    return job_name

@component(
    packages_to_install=["minio"],
    base_image="python:3.9"
)
def upload_to_minio(
    model_path: str,
    minio_endpoint: str,
    access_key: str,
    secret_key: str,
    bucket_name: str,
    object_name: str
):
    from minio import Minio
    import os

    print(f"Uploading {model_path} to {bucket_name}/{object_name}...")
    
    client = Minio(
        minio_endpoint,
        access_key=access_key,
        secret_key=secret_key,
        secure=False 
    )
    
    if not client.bucket_exists(bucket_name):
        client.make_bucket(bucket_name)
    
    client.fput_object(
        bucket_name,
        object_name,
        model_path,
    )
    print("Upload complete.")

@dsl.pipeline(
    name="PyTorch Training and Upload Pipeline",
    description="Trains a PyTorch model using Kubeflow Trainer and uploads to MinIO."
)
def training_pipeline(
    pvc_name: str = "workspace-pvc",
    model_export_path: str = "/mnt/workspace/model.pth", 
    minio_endpoint: str = "minio-service.kubeflow:9000",
    minio_bucket: str = "models",
    minio_access_key: str = "minio",
    minio_secret_key: str = "minio123",
    num_nodes: int = 4
):
    train_op = submit_training_job(
        pvc_name=pvc_name,
        model_export_path=model_export_path,
        num_nodes=num_nodes
    )
    
    upload_op = upload_to_minio(
        model_path=model_export_path,
        minio_endpoint=minio_endpoint,
        access_key=minio_access_key,
        secret_key=minio_secret_key,
        bucket_name=minio_bucket,
        object_name="fashion-mnist-model.pth"
    )
    
    upload_op.after(train_op)
    
    # Mount PVC to upload task using KFP v2 syntax
    from kfp import kubernetes as k8s
    k8s.mount_pvc(
        upload_op,
        pvc_name=pvc_name,
        mount_path="/mnt/workspace"
    )

if __name__ == "__main__":
    from kfp.compiler import Compiler
    Compiler().compile(training_pipeline, "pytorch_training_pipeline.yaml")