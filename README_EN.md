# Factor Imputer v2.0

**[中文](README.md)** | **English**

[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-39%2F39%20passing-brightgreen)](tests/)

> A professional factor data missing-value imputation system designed for quantitative investment scenarios, strictly avoiding lookahead bias to ensure valid backtesting.

---

## Overview

Factor Imputer v2.0 provides multiple Lookahead-Free imputation strategies tailored to the characteristics of financial factor data in the A-share market. It automatically selects the optimal imputation method based on factor type.

### Key Features

- **7 Factor Type Auto-Detection**: Financial, Valuation, Growth, Technical, Quality, Risk, Macro
- **6 Imputation Methods**: Cross-sectional grouped median, forward fill, rolling window, KNN rolling, EM multiple imputation, MNAR dummy variable marking
- **3 Missing Pattern Handling**: MCAR (random), block missing, mixed missing
- **Multi-dimensional Grouping**: Industry (SW), market cap, index constituents
- **Lookahead Bias Protection**: 100% avoidance of future information leakage
- **Vectorized Acceleration**: NumPy batch processing with 10-50x performance improvement

---

## Directory Structure

```
Factor_Imputer_v2.0/
├── .github/workflows/      # CI/CD (GitHub Actions)
├── config/                 # Configuration management (settings.py)
├── core/                   # Core modules
│   ├── base.py             # Base interface definition
│   ├── vectorized_imputer.py  # Vectorized imputer
│   ├── bias_guard.py       # Lookahead bias guard
│   ├── missing_diagnoser.py   # Missing pattern diagnoser
│   ├── data_loader.py      # Data loader
│   └── integrated_data_loader.py  # Integrated data loader
├── strategies/             # Imputation strategies
│   ├── cross_sectional.py  # Cross-sectional imputation
│   ├── time_series.py      # Time-series imputation
│   └── panel_hierarchical.py  # Panel hierarchical
├── integration/            # Integration workflows
│   ├── factor_type_aware_imputer.py    # Factor-type-aware imputer
│   ├── factor_type_aware_workflow.py   # Factor-type-aware workflow
│   └── real_factor_workflow.py         # Real-factor workflow
├── plugins/                # Plugin system
├── events/                 # Event system
├── monitoring/             # Performance monitoring
├── utils/                  # Utilities
├── tests/                  # Tests
│   ├── test_end_to_end.py      # End-to-end tests (14)
│   └── test_vectorized_imputer.py  # Unit tests (25)
├── benchmarks/             # Performance benchmarks
├── docs/                   # Detailed documentation
├── DEVELOPMENT_LOG.md      # Development log (Bug/Optimize/Refactor/Test)
├── CONTRIBUTING.md         # Contribution guidelines
├── LICENSE                 # MIT License
└── README.md               # This file
```

---

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/StormstoutLau/Factor_Imputer.git
cd Factor_Imputer

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

### Basic Usage

```python
import pandas as pd
from core.vectorized_imputer import VectorizedImputer

# Load data
data = pd.read_pickle('factor_data.pkl')

# Create imputer
imputer = VectorizedImputer(window=20, method='median')

# Fit and transform
imputed_data = imputer.fit_transform(data)

# Validate no lookahead bias
from core.bias_guard import LookaheadBiasGuard
guard = LookaheadBiasGuard()
is_compliant = guard.validate_imputation(data, imputed_data)
print(f"Lookahead bias compliant: {is_compliant}")
```

### Factor-Type-Aware Workflow

```python
from integration.factor_type_aware_workflow import FactorTypeAwareWorkflow

workflow = FactorTypeAwareWorkflow(
    factor_path='factor_data.pkl',
    output_dir='output'
)

config = {
    'auto_detect_factor_type': True,
    'enable_parallel': True,
    'enable_caching': True,
    'validate_compliance': True
}

results = workflow.run_complete_factor_type_aware_workflow(config)
print(f"Factor type: {results['factor_type_analysis']['factor_type']}")
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Application Layer                        │
│  ┌─────────────────┐  ┌─────────────────┐                   │
│  │ FactorTypeAware │  │   RealFactor    │                   │
│  │    Workflow     │  │    Workflow     │                   │
│  └─────────────────┘  └─────────────────┘                   │
├─────────────────────────────────────────────────────────────┤
│                   Integration Layer                         │
│  ┌─────────────────┐  ┌─────────────────┐                   │
│  │LookaheadFree    │  │ IntegratedData  │                   │
│  │IntegratedImputer│  │    Loader       │                   │
│  └─────────────────┘  └─────────────────┘                   │
├─────────────────────────────────────────────────────────────┤
│                    Strategies Layer                         │
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────────────┐   │
│  │CrossSectional│ │ TimeSeries  │ │ PanelHierarchical   │   │
│  └─────────────┘ └─────────────┘ └─────────────────────┘   │
├─────────────────────────────────────────────────────────────┤
│                       Core Layer                            │
│  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐         │
│  │  Base   │ │Vectorized│ │ Missing │ │  Bias   │         │
│  │ Imputer │ │ Imputer  │ │Diagnoser│ │ Guard   │         │
│  └─────────┘ └─────────┘ └─────────┘ └─────────┘         │
├─────────────────────────────────────────────────────────────┤
│                    Extensions Layer                         │
│  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐         │
│  │ Plugins │ │ Events  │ │ Config  │ │ Monitor │         │
│  └─────────┘ └─────────┘ └─────────┘ └─────────┘         │
└─────────────────────────────────────────────────────────────┘
```

---

## Imputation Method Decision Matrix

| Method | Cross-sectional | Time-series | Block | Missing Rate | Factor Type | Lookahead Risk |
|---------|-----------------|-------------|-------|---------------|-------------|----------------|
| Cross-sectional Grouped Median | ★★★ | - | - | <20% | Fundamental/Valuation/Quality | Very Low |
| Forward Fill | - | ★★★ | ★★ | <50% | Financial/Macro | Very Low |
| Rolling Window | - | ★★★ | ★ | <30% | Price-Volume/Volatility | Low |
| KNN Rolling | ★★★ | ★★ | - | 20-50% | High-dim Style | Medium (controllable) |
| EM Multiple Imputation | ★★ | ★★ | ★★ | 30-60% | Academic/Denoising | Low |
| MNAR Dummy Variable | ★★★ | ★ | ★ | Any | Loss/Suspension | None |

---

## Testing

```bash
# Run all tests
python -m pytest tests/ -v

# Run end-to-end tests
python -m pytest tests/test_end_to_end.py -v

# Run unit tests
python -m pytest tests/test_vectorized_imputer.py -v
```

**Latest Test Results**: 39/39 passed (Python 3.12.10, pytest 9.0.3)
- Test date: 2026-05-17
- Dependencies: scikit-learn 1.8.0, scipy 1.17.1

---

## Benchmarks

Performance benchmarks are available in the `benchmarks/` directory:

```bash
# Run benchmarks
python benchmarks/benchmark.py
```

This script tests 5 data scales (100x500 to 5000x20000) across 3 imputation methods and generates both Markdown and JSON reports.

---

## Development Log

See [DEVELOPMENT_LOG.md](DEVELOPMENT_LOG.md) for details, including:
- 15 Bug fix records (Critical/High/Medium/Low)
- P0/P1/P2 three-level performance optimizations
- File merge and refactor records
- Complete test reports

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

Quick start:
```bash
# Fork this repository
git checkout -b feature/YourFeature
git commit -m "feat: add your feature"
git push origin feature/YourFeature
# Then create a Pull Request
```

---

## Author

**StormstoutLau**

- GitHub: [@StormstoutLau](https://github.com/StormstoutLau)
- Project: [https://github.com/StormstoutLau/Factor_Imputer](https://github.com/StormstoutLau/Factor_Imputer)

---

## License

This project is licensed under the [MIT](LICENSE) License.

---

*Factor Imputer v2.0 - Lookahead-Free | Vectorized | Plugin-Ready | Production-Grade*
