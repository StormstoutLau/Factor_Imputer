# Factor Imputer v2.0

**中文** | **[English](README_EN.md)**

[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-39%2F39%20passing-brightgreen)](tests/)

> 面向量化投资场景的专业因子数据缺失值插补系统，严格避免前瞻偏差，确保回测有效性。

---

## 项目概述

Factor Imputer v2.0 针对 A 股市场金融因子数据的特点，提供多种无前瞻偏差（Lookahead-Free）的插补策略，支持根据因子类型自动选择最优插补方案。

### 核心特性

- **7 种因子类型自动识别**：财务、估值、成长、技术、质量、风险、宏观
- **6 种插补方法**：截面分组中位数、前向填充、滚动窗口、KNN 滚动、EM 多重插补、MNAR 哑变量标记
- **3 种缺失模式处理**：随机缺失、块状缺失、混合缺失
- **多维度分组策略**：行业（申万）、市值、指数成分股
- **前瞻偏差防护**：100% 避免未来信息泄露
- **向量化加速**：NumPy 批量处理，10-50 倍性能提升

---

## 目录结构

```
Factor_Imputer_v2.0/
├── .github/workflows/      # CI/CD (GitHub Actions)
├── config/                 # 配置管理 (settings.py)
├── core/                   # 核心模块
│   ├── base.py             # 基础接口定义
│   ├── vectorized_imputer.py  # 向量化插补器
│   ├── bias_guard.py       # 前瞻偏差防护
│   ├── missing_diagnoser.py   # 缺失类型诊断
│   ├── data_loader.py      # 数据加载器
│   └── integrated_data_loader.py  # 集成数据加载
├── strategies/             # 插补策略
│   ├── cross_sectional.py  # 截面插补
│   ├── time_series.py      # 时序插补
│   └── panel_hierarchical.py  # 面板分层
├── integration/            # 集成工作流
│   ├── factor_type_aware_imputer.py    # 因子类型感知插补
│   ├── factor_type_aware_workflow.py   # 因子类型感知工作流
│   └── real_factor_workflow.py         # 真实因子工作流
├── plugins/                # 插件系统
├── events/                 # 事件系统
├── monitoring/             # 性能监控
├── utils/                  # 工具
├── tests/                  # 测试
│   ├── test_end_to_end.py      # 端到端测试 (14)
│   └── test_vectorized_imputer.py  # 单元测试 (25)
├── docs/                   # 详细文档
├── examples/               # 使用示例
├── DEVELOPMENT_LOG.md      # 开发日志 (Bug/优化/重构/测试)
├── CONTRIBUTING.md         # 贡献指南
├── LICENSE                 # MIT 许可证
└── README.md               # 本文件
```

---

## 快速开始

### 安装

```bash
# 克隆仓库
git clone https://github.com/StormstoutLau/Factor_Imputer.git
cd Factor_Imputer

# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# 安装依赖
pip install -r requirements.txt
```

### 基础使用

```python
import pandas as pd
from core.vectorized_imputer import VectorizedImputer

# 加载数据
data = pd.read_pickle('factor_data.pkl')

# 创建插补器
imputer = VectorizedImputer(window=20, method='median')

# 拟合并转换
imputed_data = imputer.fit_transform(data)

# 验证无前瞻偏差
from core.bias_guard import LookaheadBiasGuard
guard = LookaheadBiasGuard()
is_compliant = guard.validate_imputation(data, imputed_data)
print(f"前瞻偏差合规: {is_compliant}")
```

### 因子类型感知工作流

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
print(f"因子类型: {results['factor_type_analysis']['factor_type']}")
```

---

## 架构设计

```
┌─────────────────────────────────────────────────────────────┐
│                      应用层 (Application)                      │
│  ┌─────────────────┐  ┌─────────────────┐                   │
│  │ FactorTypeAware │  │   RealFactor    │                   │
│  │    Workflow     │  │    Workflow     │                   │
│  └─────────────────┘  └─────────────────┘                   │
├─────────────────────────────────────────────────────────────┤
│                      集成层 (Integration)                      │
│  ┌─────────────────┐  ┌─────────────────┐                   │
│  │LookaheadFree    │  │ IntegratedData  │                   │
│  │IntegratedImputer│  │    Loader       │                   │
│  └─────────────────┘  └─────────────────┘                   │
├─────────────────────────────────────────────────────────────┤
│                      策略层 (Strategies)                       │
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────────────┐   │
│  │CrossSectional│ │ TimeSeries  │ │ PanelHierarchical   │   │
│  └─────────────┘ └─────────────┘ └─────────────────────┘   │
├─────────────────────────────────────────────────────────────┤
│                      核心层 (Core)                             │
│  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐         │
│  │  Base   │ │Vectorized│ │ Missing │ │  Bias   │         │
│  │ Imputer │ │ Imputer  │ │Diagnoser│ │ Guard   │         │
│  └─────────┘ └─────────┘ └─────────┘ └─────────┘         │
├─────────────────────────────────────────────────────────────┤
│                      扩展层 (Extensions)                       │
│  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐         │
│  │ Plugins │ │ Events  │ │ Config  │ │ Monitor │         │
│  └─────────┘ └─────────┘ └─────────┘ └─────────┘         │
└─────────────────────────────────────────────────────────────┘
```

---

## 插补方法决策矩阵

| 插补方法 | 截面缺失 | 时序缺失 | 块状缺失 | 缺失率 | 因子类型 | 前瞻风险 |
|---------|---------|---------|---------|--------|----------|----------|
| 截面分组中位数 | ★★★ | - | - | <20% | 基本面/估值/质量 | 极低 |
| 前向填充 | - | ★★★ | ★★ | <50% | 财报/宏观 | 极低 |
| 滚动窗口 | - | ★★★ | ★ | <30% | 量价/波动 | 低 |
| KNN 滚动 | ★★★ | ★★ | - | 20~50% | 高维风格 | 中（可控） |
| EM 多重插补 | ★★ | ★★ | ★★ | 30~60% | 学术/去噪 | 低 |
| MNAR 哑变量 | ★★★ | ★ | ★ | 任意 | 亏损/停牌 | 无 |

---

## 测试

```bash
# 运行全部测试
python -m pytest tests/ -v

# 运行端到端测试
python -m pytest tests/test_end_to_end.py -v

# 运行单元测试
python -m pytest tests/test_vectorized_imputer.py -v
```

**最新测试结果**：39/39 通过（Python 3.12.10, pytest 9.0.3）
- 测试时间：2026-05-17
- 依赖版本：scikit-learn 1.8.0, scipy 1.17.1

---

## 开发日志

详见 [DEVELOPMENT_LOG.md](DEVELOPMENT_LOG.md)，包含：
- 15 个 Bug 修复记录（Critical/High/Medium/Low）
- P0/P1/P2 三级性能优化
- 文件合并与重构记录
- 完整测试报告

---

## 贡献指南

详见 [CONTRIBUTING.md](CONTRIBUTING.md)。

快速开始：
```bash
# Fork 本仓库
git checkout -b feature/YourFeature
git commit -m "feat: add your feature"
git push origin feature/YourFeature
# 然后创建 Pull Request
```

---

## 作者

**StormstoutLau**

- GitHub: [@StormstoutLau](https://github.com/StormstoutLau)
- 项目地址: [https://github.com/StormstoutLau/Factor_Imputer](https://github.com/StormstoutLau/Factor_Imputer)

---

## 许可证

本项目采用 [MIT](LICENSE) 许可证。

---

*Factor Imputer v2.0 - Lookahead-Free | Vectorized | Plugin-Ready | Production-Grade*
