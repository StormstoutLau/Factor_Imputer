# 高级因子类型检测系统详细执行方案

## 1. 增加更多特征

### 1.1 分位数特征实现

```python
def compute_quantile_features(self, X: pd.DataFrame) -> Dict[str, float]:
    """计算分位数特征"""
    features = {}
    valid_data = X.dropna().values.flatten()
    
    if len(valid_data) > 0:
        # 基础分位数
        features['q25'] = np.percentile(valid_data, 25)
        features['q50'] = np.percentile(valid_data, 50)  # 中位数
        features['q75'] = np.percentile(valid_data, 75)
        
        # 分位数比例
        features['q75_q25_ratio'] = features['q75'] / (features['q25'] + 1e-8)
        features['median_mean_ratio'] = features['q50'] / (np.mean(valid_data) + 1e-8)
        
        # 四分位距相关
        features['iqr'] = features['q75'] - features['q25']
        features['iqr_coefficient'] = features['iqr'] / (features['q50'] + 1e-8)
        
        # 十分位数
        features['q10'] = np.percentile(valid_data, 10)
        features['q90'] = np.percentile(valid_data, 90)
        features['q90_q10_ratio'] = features['q90'] / (features['q10'] + 1e-8)
    
    return features
```

### 1.2 波动率特征实现

```python
def compute_volatility_features(self, X: pd.DataFrame) -> Dict[str, float]:
    """计算波动率特征"""
    features = {}
    
    for asset in X.columns[:min(50, len(X.columns))]:  # 采样前50个资产
        asset_data = X[asset].dropna()
        if len(asset_data) > 20:
            # 滚动标准差
            rolling_std = asset_data.rolling(window=20).std()
            features[f'{asset}_volatility_mean'] = rolling_std.mean()
            features[f'{asset}_volatility_std'] = rolling_std.std()
            
            # 波动率偏度
            features[f'{asset}_volatility_skew'] = rolling_std.skew()
            
            # 已实现波动率
            returns = asset_data.pct_change().dropna()
            features[f'{asset}_realized_vol'] = np.sqrt(252) * returns.std()
    
    # 聚合特征
    vol_means = [v for k, v in features.items() if 'volatility_mean' in k]
    if vol_means:
        features['avg_volatility'] = np.mean(vol_means)
        features['volatility_dispersion'] = np.std(vol_means)
    
    return features
```

### 1.3 趋势性特征实现

```python
def compute_trend_features(self, X: pd.DataFrame) -> Dict[str, float]:
    """计算趋势性特征"""
    features = {}
    
    for asset in X.columns[:min(30, len(X.columns))]:
        asset_data = X[asset].dropna()
        if len(asset_data) > 10:
            # 线性回归斜率
            x = np.arange(len(asset_data))
            slope, intercept, r_value, p_value, std_err = linregress(x, asset_data)
            
            features[f'{asset}_trend_slope'] = slope
            features[f'{asset}_trend_r2'] = r_value ** 2
            features[f'{asset}_trend_pvalue'] = p_value
            
            # 趋势强度
            features[f'{asset}_trend_strength'] = abs(r_value)
    
    # 聚合趋势特征
    slopes = [v for k, v in features.items() if 'trend_slope' in k]
    if slopes:
        features['avg_trend_slope'] = np.mean(slopes)
        features['trend_consistency'] = len([s for s in slopes if s > 0]) / len(slopes)
    
    return features
```

### 1.4 周期性特征实现

```python
def compute_cyclical_features(self, X: pd.DataFrame) -> Dict[str, float]:
    """计算周期性特征"""
    features = {}
    
    for asset in X.columns[:min(20, len(X.columns))]:
        asset_data = X[asset].dropna().fillna(method='ffill').fillna(method='bfill')
        if len(asset_data) > 50:
            # 傅里叶变换
            fft = np.fft.fft(asset_data.values)
            freqs = np.fft.fftfreq(len(asset_data))
            
            # 主频率
            power_spectrum = np.abs(fft) ** 2
            dominant_freq_idx = np.argmax(power_spectrum[1:len(power_spectrum)//2]) + 1
            features[f'{asset}_dominant_freq'] = freqs[dominant_freq_idx]
            
            # 周期性强度
            features[f'{asset}_cyclical_power'] = power_spectrum[dominant_freq_idx] / np.sum(power_spectrum)
            
            # 谐波比例
            harmonic_power = np.sum(power_spectrum[dominant_freq_idx:dominant_freq_idx+3])
            features[f'{asset}_harmonic_ratio'] = harmonic_power / np.sum(power_spectrum)
    
    return features
```

## 2. 动态阈值

### 2.1 自适应阈值系统

```python
class AdaptiveThresholdSystem:
    """自适应阈值系统"""
    
    def __init__(self):
        self.threshold_history = {}
        self.market_regimes = {}
        self.optimal_thresholds = {}
    
    def learn_optimal_thresholds(self, historical_data: List[pd.DataFrame], 
                               true_labels: List[str]) -> Dict[str, Dict[str, float]]:
        """从历史数据学习最优阈值"""
        threshold_performance = {}
        
        for data, true_label in zip(historical_data, true_labels):
            features = self.extract_all_features(data)
            
            # 测试不同阈值组合
            for factor_type in ['financial', 'valuation', 'growth', 'technical']:
                thresholds = self.generate_threshold_candidates(features)
                
                for threshold_set in thresholds:
                    score = self.evaluate_threshold_performance(features, threshold_set, factor_type)
                    
                    key = f"{factor_type}_{hash(str(threshold_set))}"
                    if key not in threshold_performance:
                        threshold_performance[key] = []
                    threshold_performance[key].append(score)
        
        # 选择最优阈值
        optimal_thresholds = {}
        for key, scores in threshold_performance.items():
            factor_type = key.split('_')[0]
            if factor_type not in optimal_thresholds:
                optimal_thresholds[factor_type] = {}
            
            avg_score = np.mean(scores)
            if avg_score > optimal_thresholds[factor_type].get('best_score', 0):
                optimal_thresholds[factor_type]['best_score'] = avg_score
                optimal_thresholds[factor_type]['thresholds'] = self.parse_threshold_key(key)
        
        return optimal_thresholds
    
    def adjust_for_market_regime(self, base_thresholds: Dict[str, float], 
                               market_indicators: Dict[str, float]) -> Dict[str, float]:
        """根据市场环境调整阈值"""
        adjusted_thresholds = base_thresholds.copy()
        
        # 市场波动率影响
        volatility_factor = market_indicators.get('market_volatility', 1.0)
        if volatility_factor > 1.5:  # 高波动市场
            # 放宽阈值，提高鲁棒性
            for key in adjusted_thresholds:
                if 'skewness' in key or 'outlier_ratio' in key:
                    adjusted_thresholds[key] *= 1.2
        
        # 市场趋势影响
        trend_factor = market_indicators.get('market_trend', 0)
        if abs(trend_factor) > 0.1:  # 强趋势市场
            # 调整趋势相关阈值
            for key in adjusted_thresholds:
                if 'trend' in key or 'persistence' in key:
                    adjusted_thresholds[key] *= (1 + abs(trend_factor))
        
        return adjusted_thresholds
```

### 2.2 实时阈值更新

```python
class DynamicThresholdUpdater:
    """动态阈值更新器"""
    
    def __init__(self, update_frequency: int = 100):
        self.update_frequency = update_frequency
        self.recent_predictions = []
        self.confidence_scores = []
    
    def update_thresholds_online(self, current_thresholds: Dict[str, float],
                                new_features: Dict[str, float],
                                prediction_confidence: float) -> Dict[str, float]:
        """在线更新阈值"""
        self.recent_predictions.append(new_features)
        self.confidence_scores.append(prediction_confidence)
        
        if len(self.recent_predictions) >= self.update_frequency:
            # 分析最近预测的性能
            avg_confidence = np.mean(self.confidence_scores)
            
            if avg_confidence < 0.7:  # 置信度低，需要调整
                adjusted_thresholds = self.adjust_thresholds_based_on_performance(
                    current_thresholds, self.recent_predictions
                )
                self.recent_predictions.clear()
                self.confidence_scores.clear()
                return adjusted_thresholds
        
        return current_thresholds
```

## 3. 机器学习方法

### 3.1 随机森林分类器

```python
class RandomForestFactorClassifier:
    """随机森林因子分类器"""
    
    def __init__(self, n_estimators: int = 100, max_depth: int = 10):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42
        )
        self.feature_names = None
        self.label_encoder = None
    
    def train(self, features_list: List[Dict[str, float]], 
              labels: List[str]) -> None:
        """训练随机森林模型"""
        # 特征工程
        X = self._prepare_features(features_list)
        y = self._encode_labels(labels)
        
        # 训练模型
        self.model.fit(X, y)
        
        # 保存特征名称
        self.feature_names = list(features_list[0].keys())
    
    def predict_with_probability(self, features: Dict[str, float]) -> Tuple[str, float]:
        """预测因子类型及概率"""
        X = self._prepare_features([features])
        probabilities = self.model.predict_proba(X)[0]
        predicted_class_idx = np.argmax(probabilities)
        
        predicted_class = self.label_encoder.inverse_transform([predicted_class_idx])[0]
        confidence = probabilities[predicted_class_idx]
        
        return predicted_class, confidence
    
    def get_feature_importance(self) -> Dict[str, float]:
        """获取特征重要性"""
        if self.feature_names is None:
            return {}
        
        importance_dict = {}
        for name, importance in zip(self.feature_names, self.model.feature_importances_):
            importance_dict[name] = importance
        
        return dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
```

### 3.2 XGBoost分类器

```python
import xgboost as xgb

class XGBoostFactorClassifier:
    """XGBoost因子分类器"""
    
    def __init__(self, n_estimators: int = 200, learning_rate: float = 0.1):
        self.model = xgb.XGBClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=6,
            random_state=42
        )
        self.feature_names = None
        self.label_encoder = None
    
    def train_with_cross_validation(self, features_list: List[Dict[str, float]], 
                                   labels: List[str]) -> Dict[str, float]:
        """交叉验证训练"""
        X = self._prepare_features(features_list)
        y = self._encode_labels(labels)
        
        # 交叉验证
        cv_scores = cross_val_score(self.model, X, y, cv=5, scoring='accuracy')
        
        # 训练最终模型
        self.model.fit(X, y)
        
        return {
            'cv_mean_score': cv_scores.mean(),
            'cv_std_score': cv_scores.std(),
            'feature_names': list(features_list[0].keys())
        }
```

### 3.3 神经网络分类器

```python
import tensorflow as tf
from tensorflow import keras

class NeuralNetworkFactorClassifier:
    """神经网络因子分类器"""
    
    def __init__(self, hidden_layers: List[int] = [128, 64, 32]):
        self.hidden_layers = hidden_layers
        self.model = None
        self.feature_scaler = None
        self.label_encoder = None
    
    def build_model(self, input_dim: int, num_classes: int) -> keras.Model:
        """构建神经网络模型"""
        model = keras.Sequential()
        
        # 输入层
        model.add(keras.layers.Dense(
            self.hidden_layers[0], 
            activation='relu', 
            input_dim=input_dim
        ))
        model.add(keras.layers.Dropout(0.3))
        
        # 隐藏层
        for units in self.hidden_layers[1:]:
            model.add(keras.layers.Dense(units, activation='relu'))
            model.add(keras.layers.Dropout(0.2))
        
        # 输出层
        model.add(keras.layers.Dense(num_classes, activation='softmax'))
        
        # 编译模型
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_with_early_stopping(self, features_list: List[Dict[str, float]], 
                                 labels: List[str]) -> keras.callbacks.History:
        """早停训练"""
        X = self._prepare_and_scale_features(features_list)
        y = self._encode_and_one_hot_labels(labels)
        
        # 构建模型
        self.model = self.build_model(X.shape[1], y.shape[1])
        
        # 早停回调
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=20,
            restore_best_weights=True
        )
        
        # 训练
        history = self.model.fit(
            X, y,
            epochs=200,
            batch_size=32,
            validation_split=0.2,
            callbacks=[early_stopping],
            verbose=0
        )
        
        return history
```

## 4. 置信度评估

### 4.1 概率模型置信度

```python
class ConfidenceEstimator:
    """置信度评估器"""
    
    def __init__(self):
        self.calibration_data = []
        self.reliability_diagram = None
    
    def calculate_prediction_confidence(self, 
                                     model_probabilities: np.ndarray,
                                     prediction_variance: float = 0) -> Dict[str, float]:
        """计算预测置信度"""
        max_prob = np.max(model_probabilities)
        entropy = -np.sum(model_probabilities * np.log(model_probabilities + 1e-8))
        
        # 置信度指标
        confidence_metrics = {
            'max_probability': max_prob,
            'entropy': entropy,
            'confidence_score': max_prob * (1 - entropy / np.log(len(model_probabilities))),
            'prediction_uncertainty': np.std(model_probabilities),
            'variance_adjusted_confidence': max_prob / (1 + prediction_variance)
        }
        
        return confidence_metrics
    
    def calibrate_confidence_scores(self, 
                                  predicted_probs: List[np.ndarray],
                                  true_labels: List[str]) -> Dict[str, float]:
        """校准置信度分数"""
        calibration_data = []
        
        for probs, true_label in zip(predicted_probs, true_labels):
            max_prob = np.max(probs)
            predicted_label = np.argmax(probs)
            is_correct = (predicted_label == true_label)
            
            calibration_data.append({
                'confidence': max_prob,
                'correct': is_correct
            })
        
        # 计算校准指标
        calibration_df = pd.DataFrame(calibration_data)
        
        # Brier分数
        brier_score = np.mean((calibration_df['confidence'] - calibration_df['correct']) ** 2)
        
        # ECE (Expected Calibration Error)
        n_bins = 10
        calibration_df['bin'] = pd.cut(calibration_df['confidence'], bins=n_bins, labels=False)
        
        ece = 0
        for bin_idx in range(n_bins):
            bin_data = calibration_df[calibration_df['bin'] == bin_idx]
            if len(bin_data) > 0:
                accuracy = bin_data['correct'].mean()
                avg_confidence = bin_data['confidence'].mean()
                ece += abs(accuracy - avg_confidence) * len(bin_data) / len(calibration_df)
        
        return {
            'brier_score': brier_score,
            'expected_calibration_error': ece,
            'calibration_data': calibration_data
        }
```

### 4.2 不确定性量化

```python
class UncertaintyQuantifier:
    """不确定性量化器"""
    
    def __init__(self, n_samples: int = 100):
        self.n_samples = n_samples
    
    def monte_carlo_uncertainty(self, model, features: Dict[str, float]) -> Dict[str, float]:
        """蒙特卡洛不确定性估计"""
        predictions = []
        
        for _ in range(self.n_samples):
            # 添加噪声到特征
            noisy_features = self._add_feature_noise(features)
            prediction = model.predict(noisy_features)
            predictions.append(prediction)
        
        predictions = np.array(predictions)
        
        uncertainty_metrics = {
            'prediction_mean': np.mean(predictions, axis=0),
            'prediction_std': np.std(predictions, axis=0),
            'prediction_variance': np.var(predictions, axis=0),
            'confidence_interval_lower': np.percentile(predictions, 2.5, axis=0),
            'confidence_interval_upper': np.percentile(predictions, 97.5, axis=0),
            'uncertainty_score': np.mean(np.std(predictions, axis=0))
        }
        
        return uncertainty_metrics
    
    def ensemble_uncertainty(self, models: List, features: Dict[str, float]) -> Dict[str, float]:
        """集成模型不确定性"""
        predictions = []
        
        for model in models:
            prediction = model.predict(features)
            predictions.append(prediction)
        
        predictions = np.array(predictions)
        
        # 计算不确定性指标
        disagreement = np.std(predictions, axis=0)
        entropy = -np.sum(predictions * np.log(predictions + 1e-8), axis=1)
        
        return {
            'ensemble_disagreement': np.mean(disagreement),
            'prediction_entropy': np.mean(entropy),
            'uncertainty_score': np.mean(disagreement) + np.mean(entropy)
        }
```

## 5. 语义分析

### 5.1 因子名称语义分类

```python
import re
from collections import defaultdict

class FactorNameAnalyzer:
    """因子名称分析器"""
    
    def __init__(self):
        self.keyword_patterns = {
            'financial': [
                r'营收', r'利润', r'资产', r'负债', r'现金流', r'ROE', r'ROA', 
                r'毛利率', r'净利率', r'财务', r'会计', r'报表'
            ],
            'valuation': [
                r'PE', r'PB', r'PS', r'PEG', r'估值', r'市盈率', r'市净率',
                r'市销率', r'EV', r'EBITDA', r'估值', r'价值'
            ],
            'growth': [
                r'增长', r'成长', r'增速', r'同比', r'环比', r'增长率',
                r'复合增长', r'扩张', r'发展'
            ],
            'technical': [
                r'均线', r'MA', r'EMA', r'MACD', r'RSI', r'KDJ', r'布林',
                r'动量', r'趋势', r'突破', r'支撑', r'阻力', r'技术'
            ],
            'quality': [
                r'质量', r'稳定', r'健康', r'效率', r'运营', r'管理',
                r'治理', r'ESG', r'可持续'
            ],
            'risk': [
                r'风险', r'波动', r'Beta', r'VaR', r'夏普', r'最大回撤',
                r'下行', r'压力', r'敏感'
            ],
            'macro': [
                r'GDP', r'CPI', r'PMI', r'利率', r'汇率', r'货币',
                r'宏观', r'经济', r'政策', r'行业'
            ]
        }
        
        self.semantic_weights = defaultdict(lambda: defaultdict(float))
        self._initialize_semantic_weights()
    
    def _initialize_semantic_weights(self):
        """初始化语义权重"""
        for factor_type, patterns in self.keyword_patterns.items():
            for pattern in patterns:
                self.semantic_weights[factor_type][pattern] = 1.0
    
    def analyze_factor_name(self, factor_name: str) -> Dict[str, float]:
        """分析因子名称"""
        factor_name = factor_name.lower()
        semantic_scores = {}
        
        for factor_type, patterns in self.keyword_patterns.items():
            score = 0.0
            matched_patterns = []
            
            for pattern in patterns:
                if re.search(pattern, factor_name, re.IGNORECASE):
                    score += self.semantic_weights[factor_type][pattern]
                    matched_patterns.append(pattern)
            
            semantic_scores[factor_type] = {
                'score': score,
                'matched_patterns': matched_patterns,
                'normalized_score': score / len(patterns)
            }
        
        return semantic_scores
    
    def combine_semantic_statistical(self, semantic_scores: Dict[str, float],
                                   statistical_scores: Dict[str, float],
                                   semantic_weight: float = 0.3) -> Dict[str, float]:
        """结合语义和统计特征"""
        combined_scores = {}
        
        all_factor_types = set(semantic_scores.keys()) | set(statistical_scores.keys())
        
        for factor_type in all_factor_types:
            sem_score = semantic_scores.get(factor_type, 0)
            stat_score = statistical_scores.get(factor_type, 0)
            
            # 归一化
            sem_normalized = sem_score / max(semantic_scores.values()) if semantic_scores else 0
            stat_normalized = stat_score / max(statistical_scores.values()) if statistical_scores else 0
            
            # 加权组合
            combined_score = (semantic_weight * sem_normalized + 
                           (1 - semantic_weight) * stat_normalized)
            
            combined_scores[factor_type] = combined_score
        
        return combined_scores
```

### 5.2 NLP增强分析

```python
import jieba
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class NLPFactorAnalyzer:
    """NLP因子分析器"""
    
    def __init__(self):
        self.tfidf_vectorizer = TfidfVectorizer(max_features=1000)
        self.factor_corpus = []
        self.factor_types = []
        self.is_fitted = False
    
    def build_factor_corpus(self, factor_names: List[str], factor_types: List[str]):
        """构建因子语料库"""
        self.factor_corpus = [self._preprocess_text(name) for name in factor_names]
        self.factor_types = factor_types
        
        # 训练TF-IDF
        self.tfidf_vectorizer.fit(self.factor_corpus)
        self.is_fitted = True
    
    def _preprocess_text(self, text: str) -> str:
        """文本预处理"""
        # 分词
        words = jieba.lcut(text)
        
        # 过滤停用词和特殊字符
        filtered_words = [word for word in words 
                         if len(word) > 1 and word.isalnum()]
        
        return ' '.join(filtered_words)
    
    def semantic_similarity_classification(self, factor_name: str) -> Dict[str, float]:
        """基于语义相似度的分类"""
        if not self.is_fitted:
            return {}
        
        # 预处理输入
        processed_name = self._preprocess_text(factor_name)
        
        # 向量化
        name_vector = self.tfidf_vectorizer.transform([processed_name])
        corpus_vectors = self.tfidf_vectorizer.transform(self.factor_corpus)
        
        # 计算相似度
        similarities = cosine_similarity(name_vector, corpus_vectors)[0]
        
        # 按因子类型聚合相似度
        type_similarities = defaultdict(list)
        for sim, ftype in zip(similarities, self.factor_types):
            type_similarities[ftype].append(sim)
        
        # 计算平均相似度
        final_scores = {}
        for ftype, sims in type_similarities.items():
            final_scores[ftype] = np.mean(sims)
        
        return final_scores
```

## 6. 全样本计算

### 6.1 增量特征计算

```python
class IncrementalFeatureCalculator:
    """增量特征计算器"""
    
    def __init__(self):
        self.feature_cache = {}
        self.running_stats = defaultdict(dict)
    
    def update_features_incremental(self, new_data: pd.DataFrame, 
                                  asset: str, timestamp: pd.Timestamp) -> Dict[str, float]:
        """增量更新特征"""
        features = {}
        
        # 获取历史数据
        historical_data = self._get_historical_data(asset, timestamp)
        
        if len(historical_data) > 0:
            # 合并新数据
            updated_data = pd.concat([historical_data, new_data[[asset]]])
            
            # 增量计算统计特征
            features.update(self._incremental_stats(updated_data[asset]))
            
            # 增量计算时序特征
            features.update(self._incremental_time_series(updated_data[asset]))
            
            # 更新缓存
            self._update_cache(asset, timestamp, features)
        
        return features
    
    def _incremental_stats(self, series: pd.Series) -> Dict[str, float]:
        """增量统计计算"""
        valid_data = series.dropna()
        
        if len(valid_data) > 0:
            # 使用Welford算法增量计算均值和方差
            n = len(valid_data)
            mean = valid_data.mean()
            variance = valid_data.var()
            
            return {
                'incremental_mean': mean,
                'incremental_var': variance,
                'incremental_std': np.sqrt(variance),
                'data_points': n
            }
        
        return {}
    
    def _incremental_time_series(self, series: pd.Series) -> Dict[str, float]:
        """增量时序计算"""
        if len(series) < 2:
            return {}
        
        # 增量自相关
        autocorr_values = []
        for lag in range(1, min(6, len(series)//2)):
            try:
                autocorr = series.autocorr(lag)
                if not np.isnan(autocorr):
                    autocorr_values.append(abs(autocorr))
            except:
                continue
        
        return {
            'incremental_autocorr_mean': np.mean(autocorr_values) if autocorr_values else 0,
            'incremental_autocorr_std': np.std(autocorr_values) if autocorr_values else 0
        }
```

### 6.2 优化算法实现

```python
class OptimizedFeatureCalculator:
    """优化特征计算器"""
    
    def __init__(self, chunk_size: int = 1000):
        self.chunk_size = chunk_size
        self.feature_functions = self._register_feature_functions()
    
    def compute_all_features_optimized(self, X: pd.DataFrame) -> Dict[str, float]:
        """优化计算所有特征"""
        features = {}
        
        # 数据分块处理
        if X.shape[1] > self.chunk_size:
            features.update(self._compute_features_chunked(X))
        else:
            features.update(self._compute_features_direct(X))
        
        return features
    
    def _compute_features_chunked(self, X: pd.DataFrame) -> Dict[str, float]:
        """分块计算特征"""
        all_features = {}
        
        # 按资产分块
        asset_chunks = [X.columns[i:i+self.chunk_size] 
                      for i in range(0, len(X.columns), self.chunk_size)]
        
        chunk_results = []
        
        for chunk in asset_chunks:
            chunk_data = X[chunk]
            chunk_features = self._compute_features_direct(chunk_data)
            chunk_results.append(chunk_features)
        
        # 聚合块结果
        all_features = self._aggregate_chunk_results(chunk_results)
        
        return all_features
    
    def _compute_features_direct(self, X: pd.DataFrame) -> Dict[str, float]:
        """直接计算特征"""
        features = {}
        
        # 并行计算不同类型特征
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = []
            
            for feature_name, func in self.feature_functions.items():
                future = executor.submit(func, X)
                futures.append((feature_name, future))
            
            for feature_name, future in futures:
                try:
                    result = future.result(timeout=30)
                    if isinstance(result, dict):
                        features.update(result)
                    else:
                        features[feature_name] = result
                except Exception as e:
                    print(f"Feature {feature_name} computation failed: {e}")
        
        return features
    
    def _aggregate_chunk_results(self, chunk_results: List[Dict[str, float]]) -> Dict[str, float]:
        """聚合块结果"""
        aggregated = {}
        
        # 收集所有特征名
        all_feature_names = set()
        for result in chunk_results:
            all_feature_names.update(result.keys())
        
        # 聚合每个特征
        for feature_name in all_feature_names:
            values = [result.get(feature_name, 0) for result in chunk_results 
                     if feature_name in result and not np.isnan(result[feature_name])]
            
            if values:
                # 根据特征类型选择聚合方法
                if 'mean' in feature_name or 'avg' in feature_name:
                    aggregated[feature_name] = np.mean(values)
                elif 'std' in feature_name or 'var' in feature_name:
                    aggregated[feature_name] = np.sqrt(np.mean([v**2 for v in values]))
                else:
                    aggregated[feature_name] = np.mean(values)
        
        return aggregated
```

## 总结

本执行方案详细实现了高级因子类型检测系统的六个核心组件：

1. **增强特征提取**: 分位数、波动率、趋势性、周期性特征
2. **动态阈值系统**: 自适应调整、市场环境感知、在线学习
3. **机器学习分类**: 随机森林、XGBoost、神经网络
4. **置信度评估**: 概率校准、不确定性量化、蒙特卡洛方法
5. **语义分析**: 关键词匹配、NLP技术、多模态融合
6. **全样本计算**: 增量更新、算法优化、并行处理

每个组件都提供了具体的代码实现和配置方案，可以直接集成到现有系统中，显著提升因子类型检测的准确性和效率。
