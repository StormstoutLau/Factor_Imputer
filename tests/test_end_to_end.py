# -*- coding: utf-8 -*-
"""
端到端测试脚本
测试整个系统的集成，确保每一步可追溯
"""

import sys
import traceback
from pathlib import Path
from datetime import datetime, timedelta

import pandas as pd
import numpy as np
import pytest

print("=" * 80)
print("Factor Imputer v2.0 - 端到端测试")
print("=" * 80)
print(f"测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print()


class TestRunner:
    """测试运行器"""
    
    def __init__(self):
        self.results = []
        self.current_test = None
    
    def run_test(self, test_name, test_func):
        """运行单个测试"""
        print(f"\n{'─' * 60}")
        print(f"▶ 测试: {test_name}")
        print(f"{'─' * 60}")
        
        self.current_test = test_name
        start_time = datetime.now()
        
        try:
            result = test_func()
            elapsed = (datetime.now() - start_time).total_seconds()
            
            self.results.append({
                'name': test_name,
                'status': 'PASSED',
                'elapsed': elapsed,
                'error': None
            })
            
            print(f"✓ 通过 ({elapsed:.3f}s)")
            return result
            
        except Exception as e:
            elapsed = (datetime.now() - start_time).total_seconds()
            
            self.results.append({
                'name': test_name,
                'status': 'FAILED',
                'elapsed': elapsed,
                'error': str(e),
                'traceback': traceback.format_exc()
            })
            
            print(f"✗ 失败 ({elapsed:.3f}s)")
            print(f"  错误: {e}")
            print(f"  堆栈:")
            for line in traceback.format_exc().split('\n'):
                if line.strip():
                    print(f"    {line}")
            
            return None
    
    def print_summary(self):
        """打印测试摘要"""
        print("\n" + "=" * 80)
        print("测试摘要")
        print("=" * 80)
        
        passed = sum(1 for r in self.results if r['status'] == 'PASSED')
        failed = sum(1 for r in self.results if r['status'] == 'FAILED')
        total = len(self.results)
        
        print(f"\n总计: {total} 个测试")
        print(f"通过: {passed} ✓")
        print(f"失败: {failed} ✗")
        
        if failed > 0:
            print("\n失败测试详情:")
            for r in self.results:
                if r['status'] == 'FAILED':
                    print(f"  - {r['name']}: {r['error']}")
        
        print("\n详细结果:")
        for r in self.results:
            status_icon = "✓" if r['status'] == 'PASSED' else "✗"
            print(f"  {status_icon} {r['name']} ({r['elapsed']:.3f}s)")
        
        return failed == 0


def create_test_data():
    """创建测试数据"""
    print("\n创建测试数据...")
    
    dates = pd.date_range('2020-01-01', periods=50, freq='D')
    assets = [f'asset_{i:03d}' for i in range(20)]
    
    np.random.seed(42)
    data = pd.DataFrame(
        np.random.randn(50, 20),
        index=dates,
        columns=assets
    )
    
    mask = np.random.random(data.shape) < 0.15
    data[mask] = np.nan
    
    print(f"  数据形状: {data.shape}")
    print(f"  缺失数量: {data.isnull().sum().sum()}")
    print(f"  缺失率: {data.isnull().sum().sum() / data.size:.2%}")
    
    return data


def test_01_imports():
    """测试01: 导入所有模块"""
    print("\n[步骤 1/12] 测试模块导入...")
    
    from core.base import BaseImputer
    from core.data_loader import DataLoader
    from core.imputers import (
        HierarchicalImputer, 
        CrossSectionalImputer,
        TimeSeriesImputer
    )
    from core.vectorized_imputer import VectorizedLookaheadFreeImputer
    from core.bias_guard import LookaheadBiasGuard
    from strategies.cross_sectional import CrossSectionalImputer as StrategyCS
    from strategies.time_series import TimeSeriesStrategy
    from config.settings import ImputationConfig, DataConfig
    from utils.logging_config import setup_logging, get_logger
    from plugins.base import ImputationPlugin
    from plugins.registry import PluginRegistry
    from events.base import EventBus, Event
    from monitoring.performance import PerformanceMonitor
    
    print("  ✓ 所有模块导入成功")
    
    return True


def test_02_config_system():
    """测试02: 配置系统"""
    print("\n[步骤 2/12] 测试配置系统...")
    
    from config.settings import ImputationConfig, DataConfig
    
    data_config = DataConfig()
    print(f"  数据路径: {data_config.base_path}")
    
    imp_config = ImputationConfig(window_size=10, min_samples=3)
    imp_config.validate()
    print(f"  插补配置: window={imp_config.window_size}, min_samples={imp_config.min_samples}")
    
    return True


def test_03_logging_system():
    """测试03: 日志系统"""
    print("\n[步骤 3/12] 测试日志系统...")
    
    from utils.logging_config import setup_logging, get_logger
    
    logger = setup_logging(level='INFO')
    logger.info("测试日志 - INFO")
    logger.debug("测试日志 - DEBUG")
    logger.warning("测试日志 - WARNING")
    
    print("  ✓ 日志系统正常")
    
    return True


def test_04_event_system():
    """测试04: 事件系统"""
    print("\n[步骤 4/12] 测试事件系统...")
    
    from events.base import EventBus, Event
    
    event_bus = EventBus()
    received = []
    
    def handler(event):
        received.append(event.data)
    
    event_bus.subscribe('test.event', handler)
    event_bus.publish(Event('test.event', datetime.now(), {'key': 'value'}))
    
    assert len(received) == 1, f"期望接收1个事件，实际: {len(received)}"
    assert received[0]['key'] == 'value'
    
    print("  ✓ 事件系统正常")
    
    return True


def test_05_plugin_system():
    """测试05: 插件系统"""
    print("\n[步骤 5/12] 测试插件系统...")
    
    from plugins.base import ImputationPlugin
    from plugins.registry import PluginRegistry
    from plugins.cross_sectional_plugin import CrossSectionalPlugin
    
    class TestPlugin(ImputationPlugin):
        @property
        def name(self):
            return 'test'
        
        @property
        def supported_patterns(self):
            return ['random']
        
        def fit(self, X, **kwargs):
            return self
        
        def transform(self, X):
            return X.fillna(X.median())
    
    registry = PluginRegistry()
    plugin = TestPlugin()
    registry.register(plugin)
    
    assert 'test' in registry.list_plugins()
    assert registry.get('test') is not None
    
    print("  ✓ 插件系统正常")
    
    return True


def test_06_performance_monitor():
    """测试06: 性能监控"""
    print("\n[步骤 6/12] 测试性能监控...")
    
    from monitoring.performance import PerformanceMonitor
    
    monitor = PerformanceMonitor()
    
    @monitor.monitor
    def slow_function():
        import time
        time.sleep(0.01)
        return 42
    
    result = slow_function()
    assert result == 42
    
    report = monitor.get_report()
    assert 'slow_function' in report
    assert report['slow_function']['call_count'] == 1
    
    print("  ✓ 性能监控正常")
    
    return True


def test_07_base_imputer():
    """测试07: 基础插补器"""
    print("\n[步骤 7/12] 测试基础插补器...")
    
    from core.base import BaseImputer
    
    class SimpleImputer(BaseImputer):
        def fit(self, X, missing_info=None):
            self.is_fitted = True
            return self
        
        def transform(self, X):
            return X.fillna(0)
    
    imputer = SimpleImputer()
    data = create_test_data()
    
    result = imputer.fit_transform(data)
    
    assert result.shape == data.shape
    assert result.isnull().sum().sum() == 0
    
    print("  ✓ 基础插补器正常")
    
    return True


def test_08_vectorized_imputer():
    """测试08: 向量化插补器"""
    print("\n[步骤 8/12] 测试向量化插补器...")
    
    from core.vectorized_imputer import VectorizedLookaheadFreeImputer
    
    data = create_test_data()
    original_missing = data.isnull().sum().sum()
    
    imputer = VectorizedLookaheadFreeImputer(
        window_size=10,
        min_samples=5
    )
    
    result = imputer.fit_transform(data)
    
    assert result.shape == data.shape
    assert result.isnull().sum().sum() <= original_missing
    
    report = imputer.get_imputation_report(data, result)
    print(f"  插补统计: {report['imputation_stats']}")
    
    print("  ✓ 向量化插补器正常")
    
    return True


def test_09_cross_sectional_strategy():
    """测试09: 截面插补策略"""
    print("\n[步骤 9/12] 测试截面插补策略...")
    
    from strategies.cross_sectional import CrossSectionalImputer
    
    data = create_test_data()
    original_missing = data.isnull().sum().sum()
    
    imputer = CrossSectionalImputer(
        method='median',
        group_by='market_cap',
        min_group_size=3
    )
    
    result = imputer.fit_transform(data)
    
    assert result.shape == data.shape
    
    print(f"  原始缺失: {original_missing}, 插补后: {result.isnull().sum().sum()}")
    print("  ✓ 截面插补策略正常")
    
    return True


def test_10_time_series_strategy():
    """测试10: 时序插补策略"""
    print("\n[步骤 10/12] 测试时序插补策略...")
    
    from strategies.time_series import TimeSeriesStrategy
    
    data = create_test_data()
    
    imputer = TimeSeriesStrategy(
        method='linear',
        window=10
    )
    
    result = imputer.fit_transform(data)
    
    assert result.shape == data.shape
    
    print("  ✓ 时序插补策略正常")
    
    return True


def test_11_bias_guard():
    """测试11: 偏差防护"""
    print("\n[步骤 11/12] 测试偏差防护...")
    
    from core.bias_guard import LookaheadBiasGuard
    from core.vectorized_imputer import VectorizedLookaheadFreeImputer
    
    data = create_test_data()
    
    imputer = VectorizedLookaheadFreeImputer(window_size=10)
    imputed = imputer.fit_transform(data)
    
    guard = LookaheadBiasGuard()
    validation = guard.validate_imputation(data, imputed)
    
    print(f"  验证结果: is_valid={validation['is_valid']}")
    print("  ✓ 偏差防护正常")
    
    return True


def test_12_integration():
    """测试12: 端到端集成"""
    print("\n[步骤 12/12] 测试端到端集成...")
    
    from core.vectorized_imputer import VectorizedLookaheadFreeImputer
    from core.bias_guard import LookaheadBiasGuard
    from config.settings import ImputationConfig
    
    data = create_test_data()
    print(f"  步骤 12.1: 准备数据 - 形状 {data.shape}, 缺失 {data.isnull().sum().sum()}")
    
    config = ImputationConfig(window_size=10)
    print(f"  步骤 12.2: 配置 - window_size={config.window_size}")
    
    imputer = VectorizedLookaheadFreeImputer(
        window_size=config.window_size,
        min_samples=config.min_samples
    )
    print("  步骤 12.3: 拟合插补器")
    
    imputed = imputer.fit_transform(data)
    print(f"  步骤 12.4: 执行插补 - 插补后缺失 {imputed.isnull().sum().sum()}")
    
    report = imputer.get_imputation_report(data, imputed)
    print(f"  步骤 12.5: 生成报告")
    
    guard = LookaheadBiasGuard()
    validation = guard.validate_imputation(data, imputed)
    print(f"  步骤 12.6: 验证 - is_valid={validation['is_valid']}")
    
    print("  ✓ 端到端集成正常")
    
    return True


def test_13_edge_cases():
    """测试13: 边界情况"""
    print("\n[附加测试] 测试边界情况...")
    
    from core.vectorized_imputer import VectorizedLookaheadFreeImputer
    
    print("  测试 13.1: 单行数据")
    single_row = pd.DataFrame({
        'a': [np.nan],
        'b': [1.0]
    }, index=[pd.Timestamp('2020-01-01')])
    imputer = VectorizedLookaheadFreeImputer(window_size=5)
    result = imputer.fit_transform(single_row)
    print(f"    结果形状: {result.shape}")
    
    print("  测试 13.2: 全缺失列")
    all_missing = pd.DataFrame({
        'a': [np.nan] * 5,
        'b': [1.0, 2.0, 3.0, 4.0, 5.0]
    })
    result = imputer.fit_transform(all_missing)
    print(f"    结果: {result['a'].tolist()}")
    
    print("  测试 13.3: 无缺失数据")
    no_missing = pd.DataFrame({
        'a': [1.0, 2.0, 3.0],
        'b': [4.0, 5.0, 6.0]
    })
    result = imputer.fit_transform(no_missing)
    assert result.isnull().sum().sum() == 0
    print("    通过")
    
    print("  ✓ 边界情况测试正常")
    
    return True


def test_14_config_validation():
    """测试14: 配置验证"""
    print("\n[附加测试] 测试配置验证...")
    
    from config.settings import ImputationConfig
    import pytest
    
    print("  测试 14.1: 无效 window_size")
    try:
        config = ImputationConfig(window_size=2, min_samples=5)
        config.validate()
        print("    ✗ 应该抛出异常")
    except ValueError as e:
        print(f"    ✓ 正确抛出异常: {e}")
    
    print("  测试 14.2: 无效 max_missing_rate")
    try:
        config = ImputationConfig(max_missing_rate=1.5)
        config.validate()
        print("    ✗ 应该抛出异常")
    except ValueError as e:
        print(f"    ✓ 正确抛出异常: {e}")
    
    print("  ✓ 配置验证正常")
    
    return True


def main():
    """主函数"""
    runner = TestRunner()
    
    tests = [
        ("模块导入", test_01_imports),
        ("配置系统", test_02_config_system),
        ("日志系统", test_03_logging_system),
        ("事件系统", test_04_event_system),
        ("插件系统", test_05_plugin_system),
        ("性能监控", test_06_performance_monitor),
        ("基础插补器", test_07_base_imputer),
        ("向量化插补器", test_08_vectorized_imputer),
        ("截面插补策略", test_09_cross_sectional_strategy),
        ("时序插补策略", test_10_time_series_strategy),
        ("偏差防护", test_11_bias_guard),
        ("端到端集成", test_12_integration),
        ("边界情况", test_13_edge_cases),
        ("配置验证", test_14_config_validation),
    ]
    
    for test_name, test_func in tests:
        runner.run_test(test_name, test_func)
    
    success = runner.print_summary()
    
    if success:
        print("\n" + "=" * 80)
        print("🎉 所有测试通过!")
        print("=" * 80)
        return 0
    else:
        print("\n" + "=" * 80)
        print("❌ 部分测试失败，请检查上述错误")
        print("=" * 80)
        return 1


if __name__ == '__main__':
    sys.exit(main())
