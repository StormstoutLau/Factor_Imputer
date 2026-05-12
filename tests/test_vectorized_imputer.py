# -*- coding: utf-8 -*-
"""
向量化插补器测试 - TDD方式
先写测试，再实现代码
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta


class TestVectorizedImputer:
    """向量化插补器测试类"""
    
    @pytest.fixture
    def sample_data(self):
        """创建标准测试数据"""
        dates = pd.date_range('2020-01-01', periods=100, freq='D')
        np.random.seed(42)
        data = pd.DataFrame(
            np.random.randn(100, 10),
            index=dates,
            columns=[f'asset_{i}' for i in range(10)]
        )
        # 添加结构化缺失：第50-60天，asset_0缺失
        data.iloc[50:60, 0] = np.nan
        # 添加随机缺失
        mask = np.random.random(data.shape) < 0.05
        data[mask] = np.nan
        return data
    
    @pytest.fixture
    def large_data(self):
        """创建大数据集测试"""
        dates = pd.date_range('2020-01-01', periods=500, freq='D')
        np.random.seed(42)
        data = pd.DataFrame(
            np.random.randn(500, 100),
            index=dates,
            columns=[f'asset_{i}' for i in range(100)]
        )
        mask = np.random.random(data.shape) < 0.1
        data[mask] = np.nan
        return data
    
    def test_import_vectorized_imputer(self):
        """测试向量化插补器可导入"""
        try:
            from core.vectorized_imputer import VectorizedLookaheadFreeImputer
            assert True
        except ImportError:
            pytest.fail("VectorizedLookaheadFreeImputer 导入失败")
    
    def test_fit_transform_basic(self, sample_data):
        """测试基本拟合和变换功能"""
        from core.vectorized_imputer import VectorizedLookaheadFreeImputer
        
        imputer = VectorizedLookaheadFreeImputer(window_size=10)
        result = imputer.fit_transform(sample_data)
        
        # 验证返回DataFrame
        assert isinstance(result, pd.DataFrame)
        assert result.shape == sample_data.shape
        assert list(result.columns) == list(sample_data.columns)
        assert list(result.index) == list(sample_data.index)
    
    def test_no_new_missing_values(self, sample_data):
        """测试没有新增缺失值"""
        from core.vectorized_imputer import VectorizedLookaheadFreeImputer
        
        imputer = VectorizedLookaheadFreeImputer(window_size=10)
        result = imputer.fit_transform(sample_data)
        
        original_missing = sample_data.isnull().sum().sum()
        result_missing = result.isnull().sum().sum()
        
        assert result_missing <= original_missing, \
            f"新增缺失值: {result_missing - original_missing}"
    
    def test_preserve_existing_values(self, sample_data):
        """测试保留已有值不变"""
        from core.vectorized_imputer import VectorizedLookaheadFreeImputer
        
        imputer = VectorizedLookaheadFreeImputer(window_size=10)
        result = imputer.fit_transform(sample_data)
        
        # 非缺失位置应该完全一致
        valid_mask = ~sample_data.isnull()
        pd.testing.assert_frame_equal(
            result[valid_mask],
            sample_data[valid_mask],
            check_exact=False,
            rtol=1e-10
        )
    
    def test_lookahead_free_property(self, sample_data):
        """测试无前瞻偏差属性"""
        from core.vectorized_imputer import VectorizedLookaheadFreeImputer
        
        imputer = VectorizedLookaheadFreeImputer(window_size=10)
        result = imputer.fit_transform(sample_data)
        
        # 验证：每个插补值只基于历史数据
        for t_idx in range(1, len(sample_data)):
            for col_idx, col in enumerate(sample_data.columns):
                if pd.isna(sample_data.iloc[t_idx, col_idx]):
                    # 插补值应该只基于 <= t_idx 的数据
                    historical_values = sample_data.iloc[:t_idx+1, col_idx].dropna()
                    if len(historical_values) > 0:
                        imputed_value = result.iloc[t_idx, col_idx]
                        # 插补值应该在历史值的合理范围内
                        hist_min = historical_values.min()
                        hist_max = historical_values.max()
                        hist_std = historical_values.std()
                        
                        # 允许一定的外推，但不应过于离谱
                        assert hist_min - 3*hist_std <= imputed_value <= hist_max + 3*hist_std, \
                            f"插补值 {imputed_value} 超出历史范围 [{hist_min}, {hist_max}]"
    
    def test_performance_improvement(self, large_data):
        """测试性能提升"""
        import time
        from core.vectorized_imputer import VectorizedLookaheadFreeImputer
        
        # 测试向量化版本性能
        vectorized_imputer = VectorizedLookaheadFreeImputer(window_size=20)
        start = time.time()
        vectorized_result = vectorized_imputer.fit_transform(large_data)
        vectorized_time = time.time() - start
        
        print(f"\n向量化版本耗时: {vectorized_time:.2f}s")
        
        # 验证结果正确性
        assert vectorized_result.isnull().sum().sum() <= large_data.isnull().sum().sum()
        
        # 500x100 数据集应该在 5 秒内完成
        assert vectorized_time < 5.0, f"性能不足: {vectorized_time:.2f}s"
    
    def test_result_consistency(self, sample_data):
        """测试结果一致性"""
        from core.vectorized_imputer import VectorizedLookaheadFreeImputer
        
        imputer1 = VectorizedLookaheadFreeImputer(window_size=10, random_state=42)
        result1 = imputer1.fit_transform(sample_data)
        
        imputer2 = VectorizedLookaheadFreeImputer(window_size=10, random_state=42)
        result2 = imputer2.fit_transform(sample_data)
        
        # 相同参数应该产生相同结果
        pd.testing.assert_frame_equal(result1, result2)
    
    def test_different_window_sizes(self, sample_data):
        """测试不同窗口大小"""
        from core.vectorized_imputer import VectorizedLookaheadFreeImputer
        
        for window_size in [5, 10, 20, 50]:
            imputer = VectorizedLookaheadFreeImputer(window_size=window_size)
            result = imputer.fit_transform(sample_data)
            
            # 验证没有新增缺失
            assert result.isnull().sum().sum() <= sample_data.isnull().sum().sum()
    
    def test_cross_sectional_imputation(self):
        """测试截面插补"""
        from core.vectorized_imputer import VectorizedLookaheadFreeImputer
        
        # 创建截面缺失数据
        dates = pd.date_range('2020-01-01', periods=10, freq='D')
        data = pd.DataFrame({
            'asset_1': [1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            'asset_2': [1.1, 2.1, 3.1, 4.1, 5.1, 6.1, 7.1, 8.1, 9.1, 10.1],
            'asset_3': [0.9, 1.9, 2.9, 3.9, 4.9, 5.9, 6.9, 7.9, 8.9, 9.9],
        }, index=dates)
        
        imputer = VectorizedLookaheadFreeImputer(
            window_size=5,
            cross_sectional_method='cross_sectional_median'
        )
        result = imputer.fit_transform(data)
        
        # 验证缺失被填充
        assert not pd.isna(result.iloc[2, 0])
        
        # 插补值应该接近同截面其他值
        expected_range = [data.iloc[2, 1], data.iloc[2, 2]]
        assert min(expected_range) - 0.5 <= result.iloc[2, 0] <= max(expected_range) + 0.5
    
    def test_all_missing_column(self):
        """测试全缺失列"""
        from core.vectorized_imputer import VectorizedLookaheadFreeImputer
        
        dates = pd.date_range('2020-01-01', periods=10, freq='D')
        data = pd.DataFrame({
            'asset_1': [np.nan] * 10,
            'asset_2': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        }, index=dates)
        
        imputer = VectorizedLookaheadFreeImputer(window_size=5)
        result = imputer.fit_transform(data)
        
        # 全缺失列应该保持缺失或填充为0
        assert result.shape == data.shape
    
    def test_single_row_data(self):
        """测试单行数据"""
        from core.vectorized_imputer import VectorizedLookaheadFreeImputer
        
        data = pd.DataFrame({
            'asset_1': [np.nan],
            'asset_2': [1.0],
        }, index=[pd.Timestamp('2020-01-01')])
        
        imputer = VectorizedLookaheadFreeImputer(window_size=5)
        result = imputer.fit_transform(data)
        
        assert result.shape == (1, 2)


class TestLoggingSystem:
    """日志系统测试"""
    
    def test_import_logging(self):
        """测试日志系统可导入"""
        try:
            from utils.logging_config import setup_logging, get_logger
            assert True
        except ImportError:
            pytest.fail("日志系统导入失败")
    
    def test_logger_creation(self):
        """测试日志器创建"""
        from utils.logging_config import setup_logging, get_logger
        
        logger = setup_logging(level='INFO')
        assert logger is not None
        assert logger.name == 'factor_imputer'
    
    def test_logger_levels(self):
        """测试日志级别"""
        from utils.logging_config import setup_logging
        import logging
        
        logger = setup_logging(level='DEBUG')
        assert logger.level == logging.DEBUG
        
        logger = setup_logging(level='INFO')
        assert logger.level == logging.INFO
        
        logger = setup_logging(level='WARNING')
        assert logger.level == logging.WARNING


class TestConfigSystem:
    """配置系统测试"""
    
    def test_import_config(self):
        """测试配置系统可导入"""
        try:
            from config.settings import ImputationConfig, DataConfig
            assert True
        except ImportError:
            pytest.fail("配置系统导入失败")
    
    def test_default_config(self):
        """测试默认配置"""
        from config.settings import ImputationConfig
        
        config = ImputationConfig()
        assert config.window_size == 20
        assert config.min_samples == 5
        assert config.max_missing_rate == 0.3
    
    def test_custom_config(self):
        """测试自定义配置"""
        from config.settings import ImputationConfig
        
        config = ImputationConfig(window_size=30, min_samples=10)
        assert config.window_size == 30
        assert config.min_samples == 10
    
    def test_config_validation(self):
        """测试配置验证"""
        from config.settings import ImputationConfig
        
        # 无效配置应该抛出异常
        with pytest.raises(ValueError):
            config = ImputationConfig(window_size=3, min_samples=5)
            config.validate()
        
        with pytest.raises(ValueError):
            config = ImputationConfig(max_missing_rate=1.5)
            config.validate()


class TestPluginSystem:
    """插件系统测试"""
    
    def test_import_plugin(self):
        """测试插件系统可导入"""
        try:
            from plugins.base import ImputationPlugin
            from plugins.registry import PluginRegistry
            assert True
        except ImportError:
            pytest.fail("插件系统导入失败")
    
    def test_plugin_registration(self):
        """测试插件注册"""
        from plugins.registry import PluginRegistry
        from plugins.cross_sectional_plugin import CrossSectionalPlugin
        
        registry = PluginRegistry()
        plugin = CrossSectionalPlugin()
        registry.register(plugin)
        
        assert 'cross_sectional' in registry.list_plugins()
        assert registry.get('cross_sectional') is not None
    
    def test_plugin_execution(self):
        """测试插件执行"""
        from plugins.registry import PluginRegistry
        from plugins.cross_sectional_plugin import CrossSectionalPlugin
        
        # 创建测试数据
        dates = pd.date_range('2020-01-01', periods=10, freq='D')
        test_data = pd.DataFrame({
            'asset_1': [1.0, np.nan, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            'asset_2': [1.1, 2.1, 3.1, 4.1, 5.1, 6.1, 7.1, 8.1, 9.1, 10.1],
        }, index=dates)
        
        registry = PluginRegistry()
        plugin = CrossSectionalPlugin()
        registry.register(plugin)
        
        result = plugin.fit(test_data).transform(test_data)
        
        assert isinstance(result, pd.DataFrame)
        assert result.shape == test_data.shape


class TestEventSystem:
    """事件系统测试"""
    
    def test_import_event(self):
        """测试事件系统可导入"""
        try:
            from events.base import EventBus, Event
            assert True
        except ImportError:
            pytest.fail("事件系统导入失败")
    
    def test_event_publish_subscribe(self):
        """测试事件发布订阅"""
        from events.base import EventBus, Event
        from datetime import datetime
        
        event_bus = EventBus()
        received_events = []
        
        def handler(event):
            received_events.append(event)
        
        event_bus.subscribe('test.event', handler)
        event_bus.publish(Event('test.event', datetime.now(), {'key': 'value'}))
        
        assert len(received_events) == 1
        assert received_events[0].type == 'test.event'


class TestPerformanceMonitor:
    """性能监控测试"""
    
    def test_import_monitor(self):
        """测试监控系统可导入"""
        try:
            from monitoring.performance import PerformanceMonitor
            assert True
        except ImportError:
            pytest.fail("监控系统导入失败")
    
    def test_monitor_decorator(self):
        """测试监控装饰器"""
        from monitoring.performance import PerformanceMonitor
        
        monitor = PerformanceMonitor()
        
        @monitor.monitor
        def test_func():
            return 42
        
        result = test_func()
        assert result == 42
        
        metrics = monitor.get_report()
        assert 'test_func' in metrics
        assert metrics['test_func']['call_count'] == 1


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
