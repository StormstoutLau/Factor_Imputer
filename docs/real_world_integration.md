# 真实世界集成方案

## 概述

本文档详细说明如何将因子缺失插补系统与真实股票数据集成，包括申万一级行业映射、停复牌状态映射等实际业务场景的完善方案。

## 1. 真实数据源集成

### 1.1 申万一级行业映射

#### 数据结构
```python
# 申万一级行业分类映射表
SW_INDUSTRY_MAPPING = {
    '000001.SZ': '银行',           # 平安银行
    '000002.SZ': '房地产',         # 万科A
    '000858.SZ': '综合',          # 五粮液
    '000895.SZ': '钢铁',          # 双汇发展
    '002415.SZ': '医药生物',       # 海康威视
    '600000.SH': '银行',           # 浦发银行
    '600036.SH': '房地产',         # 招商地产
    '600519.SH': '食品饮料',       # 贵州茅台
    '600887.SH': '钢铁',           # 伊利股份
    '000725.SZ': '电子',           # 京东方A
    # ... 更多映射
}
```

#### 行业分组配置
```python
# 按申万行业分组插补
industry_config = {
    'group_by': 'sw_industry',
    'cross_sectional_method': 'industry_median',
    'industry_mapping': SW_INDUSTRY_MAPPING,
    'min_group_size': 3  # 每个行业至少3只股票才进行行业插补
}
```

### 1.2 停复牌状态映射

#### 停复牌数据结构
```python
# 停复牌状态数据
SUSPEND_RESUME_DATA = {
    '000001.SZ': {
        '2020-01-15': {'status': 'suspend', 'reason': '重大事项'},
        '2020-01-20': {'status': 'resume', 'reason': '重大事项公布'},
    },
    '600036.SH': {
        '2020-02-10': {'status': 'suspend', 'reason': '筹划重大资产重组'},
        '2020-03-01': {'status': 'resume', 'reason': '重组方案确定'},
    },
    # ... 更多停复牌记录
}
```

#### 停牌处理策略
```python
# 停牌期间的插补策略
suspend_config = {
    'suspend_handling': 'mark_only',  # 'mark_only' | 'industry_fill' | 'model_fill'
    'suspend_indicator': True,        # 添加停牌指示变量
    'resume_fill_delay': 1,           # 复牌后延迟填充天数
}
```

## 2. 增强版分组映射实现

### 2.1 完善的分组映射系统

```python
class EnhancedGroupMapper:
    """增强版分组映射器"""
    
    def __init__(self, industry_mapping=None, market_cap_data=None, 
                 suspend_data=None, custom_mappings=None):
        self.industry_mapping = industry_mapping or {}
        self.market_cap_data = market_cap_data or {}
        self.suspend_data = suspend_data or {}
        self.custom_mappings = custom_mappings or {}
        
    def create_group_mappings(self, X: pd.DataFrame, group_by: str) -> Dict[str, List[str]]:
        """创建多维度分组映射"""
        
        if group_by == 'sw_industry':
            return self._create_industry_groups(X)
        elif group_by == 'market_cap':
            return self._create_market_cap_groups(X)
        elif group_by == 'suspend_status':
            return self._create_suspend_groups(X)
        elif group_by == 'multi_dimension':
            return self._create_multi_dimension_groups(X)
        else:
            return self._create_custom_groups(X, group_by)
    
    def _create_industry_groups(self, X: pd.DataFrame) -> Dict[str, List[str]]:
        """创建行业分组"""
        groups = {}
        
        for asset in X.columns:
            industry = self.industry_mapping.get(asset, '其他')
            if industry not in groups:
                groups[industry] = []
            groups[industry].append(asset)
        
        # 过滤掉太小的行业组
        min_group_size = 3
        filtered_groups = {
            industry: assets for industry, assets in groups.items() 
            if len(assets) >= min_group_size
        }
        
        return filtered_groups
    
    def _create_market_cap_groups(self, X: pd.DataFrame) -> Dict[str, List[str]]:
        """创建市值分组"""
        groups = {
            'large_cap': [],
            'mid_cap': [],
            'small_cap': []
        }
        
        # 获取市值数据并排序
        market_caps = []
        for asset in X.columns:
            cap = self.market_cap_data.get(asset, 0)
            market_caps.append((asset, cap))
        
        market_caps.sort(key=lambda x: x[1], reverse=True)
        
        # 按市值三分组
        n_assets = len(market_caps)
        large_cap_assets = [asset for asset, _ in market_caps[:n_assets//3]]
        mid_cap_assets = [asset for asset, _ in market_caps[n_assets//3:2*n_assets//3]]
        small_cap_assets = [asset for asset, _ in market_caps[2*n_assets//3:]]
        
        groups['large_cap'] = large_cap_assets
        groups['mid_cap'] = mid_cap_assets
        groups['small_cap'] = small_cap_assets
        
        return groups
    
    def _create_suspend_groups(self, X: pd.DataFrame) -> Dict[str, List[str]]:
        """创建停牌状态分组"""
        groups = {
            'trading': [],
            'suspended': []
        }
        
        for asset in X.columns:
            # 检查当前是否停牌
            is_suspended = self._is_currently_suspended(asset)
            if is_suspended:
                groups['suspended'].append(asset)
            else:
                groups['trading'].append(asset)
        
        return groups
    
    def _create_multi_dimension_groups(self, X: pd.DataFrame) -> Dict[str, List[str]]:
        """创建多维度分组（行业+市值）"""
        groups = {}
        
        for asset in X.columns:
            industry = self.industry_mapping.get(asset, '其他')
            market_cap = self.market_cap_data.get(asset, 0)
            
            # 确定市值等级
            if market_cap > 1000:  # 亿元
                cap_tier = 'large'
            elif market_cap > 200:
                cap_tier = 'mid'
            else:
                cap_tier = 'small'
            
            group_name = f"{industry}_{cap_tier}"
            if group_name not in groups:
                groups[group_name] = []
            groups[group_name].append(asset)
        
        # 过滤小分组
        min_group_size = 3
        filtered_groups = {
            group: assets for group, assets in groups.items()
            if len(assets) >= min_group_size
        }
        
        return filtered_groups
    
    def _is_currently_suspended(self, asset: str) -> bool:
        """检查股票当前是否停牌"""
        if asset not in self.suspend_data:
            return False
        
        suspend_records = self.suspend_data[asset]
        latest_record = None
        
        # 找到最新的记录
        for date, record in sorted(suspend_records.items()):
            latest_record = (date, record)
        
        if latest_record:
            _, record = latest_record
            return record['status'] == 'suspend'
        
        return False
```

### 2.2 增强版无前瞻偏差插补器

```python
class RealWorldLookaheadFreeImputer(LookaheadFreeImputer):
    """真实世界无前瞻偏差插补器"""
    
    def __init__(self, group_mapper=None, suspend_config=None, **params):
        super().__init__(**params)
        self.group_mapper = group_mapper
        self.suspend_config = suspend_config or {}
        self.suspend_indicators = {}
        
    def fit(self, X: pd.DataFrame, missing_info: Dict[str, Any] = None) -> 'RealWorldLookaheadFreeImputer':
        """拟合真实世界插补器"""
        # 使用增强版分组映射器
        if self.group_mapper and self.group_by:
            self.group_mappings = self.group_mapper.create_group_mappings(X, self.group_by)
        
        # 创建停牌状态映射
        if self.group_mapper:
            self.suspend_mappings = self.group_mapper.create_group_mappings(X, 'suspend_status')
        
        self.is_fitted = True
        return self
    
    def _add_missing_indicators(self, original_data: pd.DataFrame,
                               imputed_data: pd.DataFrame) -> pd.DataFrame:
        """添加增强版缺失指示变量"""
        result_data = super()._add_missing_indicators(original_data, imputed_data)
        
        # 添加停牌指示变量
        if self.suspend_config.get('suspend_indicator', True):
            result_data = self._add_suspend_indicators(original_data, result_data)
        
        # 添加行业缺失指示变量
        if self.group_by == 'sw_industry':
            result_data = self._add_industry_missing_indicators(original_data, result_data)
        
        return result_data
    
    def _add_suspend_indicators(self, original_data: pd.DataFrame,
                               result_data: pd.DataFrame) -> pd.DataFrame:
        """添加停牌指示变量"""
        for asset in original_data.columns:
            suspend_indicator_name = f"{asset}_suspended"
            
            # 创建停牌指示变量
            suspend_indicator = []
            
            for time_point in original_data.index:
                is_suspended = self._is_suspended_at_time(asset, time_point)
                suspend_indicator.append(1 if is_suspended else 0)
            
            result_data[suspend_indicator_name] = suspend_indicator
            self.suspend_indicators[asset] = suspend_indicator_name
        
        return result_data
    
    def _add_industry_missing_indicators(self, original_data: pd.DataFrame,
                                       result_data: pd.DataFrame) -> pd.DataFrame:
        """添加行业缺失指示变量"""
        if not self.group_mapper:
            return result_data
        
        # 对每个行业创建缺失指示变量
        for industry, assets in self.group_mappings.items():
            industry_missing_name = f"industry_{industry}_missing"
            
            # 计算该行业在每个时间点的缺失比例
            industry_missing_ratio = []
            
            for time_point in original_data.index:
                industry_data = original_data.loc[time_point, assets]
                missing_ratio = industry_data.isnull().sum() / len(industry_data)
                industry_missing_ratio.append(missing_ratio)
            
            result_data[industry_missing_name] = industry_missing_ratio
        
        return result_data
    
    def _is_suspended_at_time(self, asset: str, time_point: pd.Timestamp) -> bool:
        """检查指定时间点是否停牌"""
        if not self.group_mapper or asset not in self.group_mapper.suspend_data:
            return False
        
        suspend_records = self.group_mapper.suspend_data[asset]
        
        for date, record in suspend_records.items():
            record_date = pd.to_datetime(date)
            
            if record['status'] == 'suspend' and record_date <= time_point:
                # 检查是否在该时间点之前复牌
                resume_date = self._find_resume_date(asset, record_date, time_point)
                if resume_date is None or resume_date > time_point:
                    return True
        
        return False
    
    def _find_resume_date(self, asset: str, suspend_date: pd.Timestamp, 
                         current_time: pd.Timestamp) -> Optional[pd.Timestamp]:
        """查找复牌日期"""
        suspend_records = self.group_mapper.suspend_data[asset]
        
        for date, record in suspend_records.items():
            record_date = pd.to_datetime(date)
            if (record['status'] == 'resume' and 
                record_date > suspend_date and 
                record_date <= current_time):
                return record_date
        
        return None
```

## 3. 真实数据使用示例

### 3.1 数据准备

```python
# 加载真实数据
def load_real_world_data():
    """加载真实世界数据"""
    
    # 1. 加载因子数据
    factor_data = pd.read_pickle('factor_data_2020.pkl')
    
    # 2. 加载申万行业映射
    sw_industry_mapping = pd.read_csv('sw_industry_mapping.csv')
    sw_industry_dict = dict(zip(sw_industry_mapping['stock_code'], 
                               sw_industry_mapping['industry_name']))
    
    # 3. 加载市值数据
    market_cap_data = pd.read_csv('market_cap_2020.csv', 
                                  index_col='date', 
                                  parse_dates=['date'])
    market_cap_dict = market_cap_data.iloc[-1].to_dict()  # 使用最新市值
    
    # 4. 加载停复牌数据
    suspend_data = pd.read_json('suspend_resume_data_2020.json')
    
    return factor_data, sw_industry_dict, market_cap_dict, suspend_data

# 创建增强版分组映射器
group_mapper = EnhancedGroupMapper(
    industry_mapping=sw_industry_dict,
    market_cap_data=market_cap_dict,
    suspend_data=suspend_data
)
```

### 3.2 配置和执行

```python
# 配置真实世界插补器
config = {
    'group_by': 'sw_industry',
    'cross_sectional_method': 'industry_median',
    'time_series_method': 'rolling_ffill',
    'model_method': 'rolling_rf',
    'window_size': 20,
    'min_samples': 5,
    'group_mapper': group_mapper,
    'suspend_config': {
        'suspend_handling': 'mark_only',
        'suspend_indicator': True,
        'resume_fill_delay': 1
    }
}

# 创建插补器
imputer = RealWorldLookaheadFreeImputer(**config)

# 执行插补
imputed_data = imputer.fit_transform(factor_data)

# 验证结果
validation = imputer.validate_lookahead_free(factor_data, imputed_data)
print(f"验证结果: {'通过' if validation['is_lookahead_free'] else '失败'}")
```

## 4. 缺失指示变量详解

### 4.1 原始缺失指示变量

```python
# 对每个资产的原始缺失状态
for asset in original_data.columns:
    indicator_name = f"{asset}_missing"
    # 1 = 原始数据缺失, 0 = 原始数据存在
    result_data[indicator_name] = original_data[asset].isnull().astype(int)
```

**用途：**
- 标记MNAR缺失模式
- 作为模型输入特征
- 控制基于缺失状态的交易策略

### 4.2 停牌指示变量

```python
# 对每个资产的停牌状态
for asset in original_data.columns:
    indicator_name = f"{asset}_suspended"
    # 1 = 停牌, 0 = 正常交易
    result_data[indicator_name] = suspend_status.astype(int)
```

**用途：**
- 区分停牌导致的缺失vs其他原因缺失
- 在策略中避免交易停牌股票
- 分析停牌对因子表现的影响

### 4.3 行业缺失指示变量

```python
# 对每个行业的整体缺失情况
for industry, assets in industry_groups.items():
    indicator_name = f"industry_{industry}_missing"
    # 行业内缺失比例
    result_data[indicator_name] = industry_missing_ratio
```

**用途：**
- 识别行业层面的数据问题
- 在行业轮动策略中调整权重
- 监控数据质量

### 4.4 多维度缺失指示变量

```python
# 组合维度的缺失指示
def create_multi_dimension_indicators(original_data, group_mappings):
    """创建多维度缺失指示变量"""
    
    for dimension, groups in group_mappings.items():
        for group_name, assets in groups.items():
            # 创建组合指示变量
            indicator_name = f"{dimension}_{group_name}_missing_ratio"
            
            # 计算该组在每个时间点的缺失比例
            group_missing_ratio = []
            for time_point in original_data.index:
                group_data = original_data.loc[time_point, assets]
                missing_ratio = group_data.isnull().sum() / len(group_data)
                group_missing_ratio.append(missing_ratio)
            
            result_data[indicator_name] = group_missing_ratio
```

## 5. 实际应用场景

### 5.1 量化策略集成

```python
class QuantStrategyWithMissingIndicators:
    """带缺失指示变量的量化策略"""
    
    def __init__(self, imputed_data, missing_indicators):
        self.imputed_data = imputed_data
        self.missing_indicators = missing_indicators
    
    def calculate_signals(self, date):
        """计算交易信号"""
        signals = {}
        
        for asset in self.imputed_data.columns:
            # 获取因子值
            factor_value = self.imputed_data.loc[date, asset]
            
            # 获取缺失指示变量
            missing_indicator = self.missing_indicators.get(f"{asset}_missing", 0)
            suspend_indicator = self.missing_indicators.get(f"{asset}_suspended", 0)
            
            # 基于缺失状态调整信号
            if missing_indicator == 1:
                # 原始数据缺失，降低信号权重
                signal = factor_value * 0.5
            elif suspend_indicator == 1:
                # 停牌状态，不产生信号
                signal = 0
            else:
                # 正常状态
                signal = factor_value
            
            signals[asset] = signal
        
        return signals
```

### 5.2 风险管理

```python
def calculate_missing_adjusted_weights(weights, missing_indicators, date):
    """基于缺失指示变量调整权重"""
    
    adjusted_weights = weights.copy()
    
    for asset in weights.index:
        missing_indicator = missing_indicators.get(f"{asset}_missing", 0)
        suspend_indicator = missing_indicators.get(f"{asset}_suspended", 0)
        
        if missing_indicator == 1:
            # 缺失数据降低权重
            adjusted_weights[asset] *= 0.7
        elif suspend_indicator == 1:
            # 停牌清零权重
            adjusted_weights[asset] = 0
    
    # 重新归一化权重
    total_weight = adjusted_weights.sum()
    if total_weight > 0:
        adjusted_weights = adjusted_weights / total_weight
    
    return adjusted_weights
```

## 6. 性能优化建议

### 6.1 数据预处理优化

```python
# 预计算分组映射
def precompute_group_mappings(factor_data, mappings):
    """预计算并缓存分组映射"""
    
    cache_key = hashlib.md5(str(factor_data.shape).encode()).hexdigest()
    cache_file = f"group_mappings_{cache_key}.pkl"
    
    if os.path.exists(cache_file):
        return pd.read_pickle(cache_file)
    
    # 计算分组映射
    group_mapper = EnhancedGroupMapper(**mappings)
    group_mappings = group_mapper.create_group_mappings(factor_data, 'sw_industry')
    
    # 缓存结果
    pd.to_pickle(group_mappings, cache_file)
    
    return group_mappings
```

### 6.2 批量处理优化

```python
def batch_impute_with_indicators(factor_data_list, config):
    """批量处理多个因子数据"""
    
    results = []
    
    # 预计算共享的分组映射
    sample_data = factor_data_list[0]
    group_mapper = EnhancedGroupMapper(**config['group_mapper_params'])
    
    for i, factor_data in enumerate(factor_data_list):
        print(f"处理第 {i+1}/{len(factor_data_list)} 个因子数据")
        
        # 使用共享的分组映射器
        config['group_mapper'] = group_mapper
        
        # 执行插补
        imputer = RealWorldLookaheadFreeImputer(**config)
        imputed_data = imputer.fit_transform(factor_data)
        
        results.append(imputed_data)
    
    return results
```

## 7. 总结

真实世界集成方案通过以下方式完善了因子缺失插补系统：

1. **申万行业映射**：提供准确的行业分组信息
2. **停复牌状态**：区分停牌导致的缺失vs其他缺失
3. **多维度指示变量**：全面标记各种缺失状态
4. **业务逻辑集成**：符合实际业务场景的处理方式
5. **性能优化**：支持大规模数据处理

这套方案确保了插补结果既符合统计要求，又满足实际业务需求，为量化投资提供了可靠的数据基础。
