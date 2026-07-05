# Contributing Guidelines

**[中文](CONTRIBUTING.md)** | **English**

Thank you for your interest in the Factor Imputer project!

## How to Contribute

### Reporting Issues

If you find a bug or have a feature suggestion, please submit it via GitHub Issues.

When reporting an issue, please include:
- A clear description of the problem
- Steps to reproduce
- Expected and actual behavior
- Environment information (Python version, operating system, etc.)

### Submitting Code

1. Fork this repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

### Code Standards

- Follow PEP 8 style guidelines
- Add appropriate type annotations
- Write unit tests
- Update relevant documentation

### Development Environment Setup

```bash
# Clone the repository
git clone https://github.com/StormstoutLau/Factor_Imputer.git
cd Factor_Imputer

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows

# Install development dependencies
pip install -e ".[dev]"

# Run tests
pytest
```

## Code Review Process

All submissions must pass:
- Automated tests
- Code style checks
- Review by at least one maintainer

## Code of Conduct

Please be kind and respectful, and work together to maintain a positive community atmosphere.
