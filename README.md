# llmOps

A complete MLOps pipeline for distributed PyTorch training using Kubeflow Pipelines and MinIO on Kubernetes.

## 📋 Overview

This project demonstrates a production-ready machine learning operations (MLOps) workflow that:
- Trains a PyTorch model (Fashion-MNIST CNN) using distributed training across multiple nodes
- Leverages Kubeflow Pipelines for workflow orchestration
- Stores trained models in MinIO object storage
- Runs on Kubernetes for scalability and reliability

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Kubeflow Pipeline                        │
│                                                             │
│  ┌──────────────────┐         ┌─────────────────────┐     │
│  │  Training Job    │────────▶│  Upload to MinIO    │     │
│  │  (PyTorchJob)    │         │                     │     │
│  │  - 4 Worker Nodes│         │  - Model Storage    │     │
│  │  - Distributed   │         │  - Versioning       │     │
│  └──────────────────┘         └─────────────────────┘     │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

## 🚀 Features

- **Distributed Training**: Multi-node PyTorch distributed training using Kubeflow Training Operator
- **Pipeline Orchestration**: Automated workflow using Kubeflow Pipelines
- **Model Storage**: MinIO integration for artifact management
- **Kubernetes Native**: Fully containerized and cloud-ready
- **Monitoring**: Pipeline run tracking and monitoring utilities

## 📁 Project Structure

```
llmOps/
├── pipeline.py                          # Main KFP pipeline definition
├── submit_pipeline.py                   # Pipeline submission script
├── monitor_run.py                       # Run monitoring utility
├── pytorch_training_pipeline.yaml       # Compiled pipeline YAML
├── minio-deploy.yaml                    # MinIO Kubernetes deployment
├── minio-pv.yaml                        # MinIO persistent volume
├── mysql-pv.yaml                        # MySQL persistent volume (for KFP metadata)
├── pvc.yaml                             # Persistent volume claim for workspace
├── kfp-nodeport.yaml                    # KFP UI NodePort service
└── pyproject.toml                       # Python project configuration
```

## 🛠️ Prerequisites

- Kubernetes cluster (v1.20+)
- kubectl configured to access your cluster
- Python 3.12+
- Kubeflow Pipelines installed on the cluster
- Kubeflow Training Operator installed

## 📦 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/lodjim/llmOps.git
cd llmOps
```

### 2. Set Up Python Environment

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install kfp kubeflow-training minio torch torchvision
```

### 3. Deploy Infrastructure

#### Deploy MinIO (Object Storage)

```bash
kubectl apply -f minio-pv.yaml
kubectl apply -f minio-deploy.yaml
```

#### Deploy Persistent Volume Claims

```bash
kubectl apply -f pvc.yaml
```

#### Expose Kubeflow Pipelines UI (Optional)

```bash
kubectl apply -f kfp-nodeport.yaml
```

## 🎯 Usage

### 1. Compile the Pipeline

```bash
python pipeline.py
```

This generates `pytorch_training_pipeline.yaml`.

### 2. Port-Forward to Kubeflow Pipelines

```bash
kubectl port-forward -n kubeflow svc/ml-pipeline-ui 8888:80
```

### 3. Submit the Pipeline

```bash
python submit_pipeline.py
```

The script will:
- Connect to KFP at `http://localhost:8888`
- Submit the training pipeline
- Return a run ID and link to monitor progress

### 4. Monitor Pipeline Execution

```bash
python monitor_run.py <RUN_ID>
```

Or visit the Kubeflow UI at: `http://localhost:8888`

## 🔧 Pipeline Components

### 1. Training Component (`submit_training_job`)

- **Purpose**: Submits a distributed PyTorch training job
- **Model**: CNN for Fashion-MNIST classification
- **Configuration**:
  - 4 worker nodes (configurable)
  - 3 CPU, 2Gi memory per node
  - GPU support available
  - Distributed training using PyTorch DDP

### 2. Upload Component (`upload_to_minio`)

- **Purpose**: Uploads trained model to MinIO
- **Configuration**:
  - Endpoint: `minio-service.kubeflow:9000`
  - Bucket: `models`
  - Default credentials: `minio/minio123`

## ⚙️ Configuration

### Pipeline Parameters

Edit `pipeline.py` to customize:

```python
def training_pipeline(
    pvc_name: str = "workspace-pvc",
    model_export_path: str = "/mnt/workspace/model.pth",
    minio_endpoint: str = "minio-service.kubeflow:9000",
    minio_bucket: str = "models",
    minio_access_key: str = "minio",
    minio_secret_key: str = "minio123",
    num_nodes: int = 4
):
```

### MinIO Configuration

Update credentials in `minio-deploy.yaml`:

```yaml
env:
  - name: MINIO_ROOT_USER
    value: "minio"
  - name: MINIO_ROOT_PASSWORD
    value: "minio123"
```

## 📊 Model Details

**Architecture**: Convolutional Neural Network (CNN)
- Conv Layer 1: 1→20 channels, 5×5 kernel
- Conv Layer 2: 20→50 channels, 5×5 kernel
- FC Layer 1: 800→500 neurons
- FC Layer 2: 500→10 neurons (output)

**Dataset**: Fashion-MNIST
- 60,000 training images
- 10 classes (clothing categories)
- 28×28 grayscale images

**Training**:
- Optimizer: SGD (lr=0.1, momentum=0.9)
- Loss: Negative Log Likelihood
- Epochs: 3
- Batch Size: 100

## 🔍 Troubleshooting

### Pipeline Submission Fails

```bash
# Check KFP is running
kubectl get pods -n kubeflow | grep ml-pipeline

# Verify port-forward
curl http://localhost:8888
```

### Training Job Fails

```bash
# Check PyTorchJob status
kubectl get pytorchjobs

# View logs
kubectl logs -l training.kubeflow.org/job-name=pytorch-training
```

### MinIO Connection Issues

```bash
# Check MinIO pods
kubectl get pods | grep minio

# Test MinIO service
kubectl port-forward svc/minio-service 9000:9000
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📝 License

This project is open source and available under the MIT License.

## 🔗 Resources

- [Kubeflow Pipelines Documentation](https://www.kubeflow.org/docs/components/pipelines/)
- [Kubeflow Training Operator](https://www.kubeflow.org/docs/components/training/)
- [MinIO Documentation](https://min.io/docs/minio/kubernetes/upstream/)
- [PyTorch Distributed Training](https://pytorch.org/tutorials/beginner/dist_overview.html)

## 👤 Author

**lodjim**
- GitHub: [@lodjim](https://github.com/lodjim)

---

⭐ If you find this project helpful, please consider giving it a star!
