"""
Factor Imputer 基本使用示例
"""

import pandas as pd
import numpy as np
from core.vectorized_imputer import VectorizedLookaheadFreeImputer


def basic_example():
    """基本使用示例"""
    # 创建示例数据
    dates = pd.date_range('2020-01-01', periods=100, freq='D')
    np.random.seed(42)
    data = pd.DataFrame(
        np.random.randn(100, 5),
        index=dates,
        columns=['asset_1', 'asset_2', 'asset_3', 'asset_4', 'asset_5']
    )
    
    # 添加缺失值
    mask = np.random.random(data.shape) < 0.1
    data[mask] = np.nan
    
    print("原始数据缺失率:", data.isnull().sum().sum() / data.size)
    
    # 创建插补器
    imputer = VectorizedLookaheadFreeImputer(
        window_size=20,
        min_samples=5
    )
    
    # 执行插补
    result = imputer.fit_transform(data)
    
    print("插补后缺失率:", result.isnull().sum().sum() / result.size)
    print("插补统计:", imputer.imputation_stats)
    
    return result


if __name__ == '__main__':
    basic_example()
