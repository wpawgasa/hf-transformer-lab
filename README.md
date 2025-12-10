# Hugging Face Transformers Research Project

A comprehensive, research-oriented yet production-ready framework for developing, training, evaluating, and deploying NLP models with Hugging Face Transformers.

## 🎯 Project Overview

This project bridges the gap between rapid experimentation and stable production deployment, enabling researchers to fine-tune state-of-the-art transformer models and reliably bring them to applications.

### Core Capabilities

- **Model Loading & Customization**: Load pre-trained models (BERT, T5, LLaMA) and add custom heads
- **Training & Fine-tuning**: Full pipelines with single/multi-GPU support, LoRA/PEFT integration
- **Evaluation & Benchmarking**: GLUE, SuperGLUE, SQuAD, Long Range Arena, robustness tests
- **Experiment Tracking**: Integrated DVC + MLflow for reproducibility
- **Model Deployment**: ONNX/quantization optimization, FastAPI serving, Docker containers

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/wpawgasa/hf-transformer-lab.git
cd hf-transformer-lab

# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment and install dependencies
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
uv pip install -r requirements.txt

# Install package in editable mode
uv pip install -e .

# Install pre-commit hooks (optional)
uv pip install pre-commit
pre-commit install
```

### Basic Usage

```python
# Train a model
python scripts/train.py --config configs/experiments/experiment_1.yaml

# Evaluate a model
python scripts/evaluate.py --model models/final/best_model --dataset glue --task sst2

# Serve a model via API
python scripts/serve.py --model models/final/best_model --port 8000
```

## 📁 Project Structure

```
hf-transformer-lab/
├── src/                    # All source code
│   ├── config/            # Configuration management
│   ├── data/              # Data loading and preprocessing
│   ├── models/            # Model loading and customization
│   ├── training/          # Training loops and callbacks
│   ├── evaluation/        # Evaluation and benchmarking
│   ├── experiment/        # Experiment tracking
│   ├── deployment/        # Inference and API serving
│   └── utils/             # General utilities
├── scripts/               # CLI entry points
├── configs/               # YAML configurations
├── data/                  # Datasets (DVC tracked)
├── models/                # Model checkpoints (DVC tracked)
├── results/               # Experiment outputs
├── tests/                 # Unit and integration tests
├── notebooks/             # Jupyter notebooks
├── docs/                  # Documentation
└── docker/                # Docker configurations
```

## 🔧 Technology Stack

- **Framework**: PyTorch + Hugging Face Transformers (v5.x)
- **Package Manager**: uv (fast Python package installer)
- **Data**: Hugging Face Datasets
- **Configuration**: YAML + Pydantic/Hydra
- **Experiment Tracking**: DVC + MLflow
- **Deployment**: FastAPI, Docker, ONNX Runtime
- **Testing**: pytest

## 📖 Documentation

- [Setup Guide](docs/setup.md) - Installation and environment setup
- [Quick Start](docs/quickstart.md) - Your first experiment
- [Architecture](docs/architecture.md) - Design decisions and structure
- [Training Guide](docs/training_guide.md) - How to train models
- [Evaluation Guide](docs/evaluation_guide.md) - Benchmarking and metrics
- [Deployment Guide](docs/deployment.md) - Serving models in production
- [Implementation Guide](CLAUDE.md) - Complete implementation checklist

## 🎓 Examples

### Fine-tune BERT on GLUE

```python
# Create experiment config: configs/experiments/bert_glue.yaml
# Then run:
python scripts/train.py --config configs/experiments/bert_glue.yaml
```

### Evaluate on Benchmarks

```bash
# Run full GLUE benchmark
python scripts/benchmark.py --model models/final/best_model --suite glue

# Run robustness tests
python scripts/benchmark.py --model models/final/best_model --suite robustness
```

### Deploy via Docker

```bash
# Build image
docker build -t hf-transformer-lab -f docker/Dockerfile .

# Run container
docker run -p 8000:8000 hf-transformer-lab

# Test API
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"texts": ["This is a great movie!"]}'
```

## 🧪 Testing

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest --cov=src tests/

# Run specific test file
pytest tests/test_data.py
```

## 📊 Experiment Tracking

### Using DVC

```bash
# Run experiment
dvc exp run -n experiment_1

# Compare experiments
dvc exp show

# View metrics
dvc metrics show
```

### Using MLflow

```bash
# Start MLflow UI
mlflow ui

# View experiments at http://localhost:5000
```

## 🤝 Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](docs/contributing.md) for guidelines.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Run tests and linting
5. Commit your changes (`git commit -m 'Add amazing feature'`)
6. Push to the branch (`git push origin feature/amazing-feature`)
7. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Hugging Face](https://huggingface.co/) for the Transformers library
- [PyTorch](https://pytorch.org/) for the deep learning framework
- [MLflow](https://mlflow.org/) for experiment tracking
- [DVC](https://dvc.org/) for data version control
- [uv](https://github.com/astral-sh/uv) for fast package management

## 📮 Contact

For questions or support, please open an issue on GitHub.

---

**Note**: This is a research project. For production use, ensure thorough testing and validation.
