# 贡献指南

**中文** | **[English](CONTRIBUTING_EN.md)**

感谢您对 Factor Imputer 项目的关注！

## 如何贡献

### 报告问题

如果您发现了 bug 或有功能建议，请通过 GitHub Issues 提交。

提交问题时请包含：
- 问题的清晰描述
- 复现步骤
- 期望行为和实际行为
- 环境信息（Python 版本、操作系统等）

### 提交代码

1. Fork 本仓库
2. 创建您的功能分支 (`git checkout -b feature/AmazingFeature`)
3. 提交您的更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 打开一个 Pull Request

### 代码规范

- 遵循 PEP 8 代码风格
- 添加适当的类型注解
- 编写单元测试
- 更新相关文档

### 开发环境设置

```bash
# 克隆仓库
git clone https://github.com/StormstoutLau/Factor_Imputer.git
cd Factor_Imputer

# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate  # Windows

# 安装开发依赖
pip install -e ".[dev]"

# 运行测试
pytest
```

## 代码审查流程

所有提交都需要通过：
- 自动化测试
- 代码风格检查
- 至少一位维护者的审查

## 行为准则

请保持友善和尊重，共同维护良好的社区氛围。
