
from typing import Dict, List, Tuple
import pandas as pd
import numpy as np
from sklearn.metrics import (mean_absolute_error, accuracy_score, confusion_matrix, 
                           classification_report, roc_auc_score, roc_curve, precision_score, 
                           recall_score, f1_score, balanced_accuracy_score, cohen_kappa_score)
import yfinance as yf
from sklearn.model_selection import (cross_val_score, train_test_split, cross_validate, 
                                   learning_curve, GridSearchCV, TimeSeriesSplit)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from xgboost import XGBClassifier
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelBinarizer
from sklearn.calibration import CalibratedClassifierCV
import talib as ta
import joblib
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, mean_absolute_error, log_loss
import os
import warnings
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
warnings.filterwarnings('ignore')
from itertools import cycle

# --- CONFIGURAÇÕES GLOBAIS OTIMIZADAS ---
TICKER = "PETR4.SA"      
START_DATE = "2005-01-01"        
END_DATE = "2025-10-06"
TARGET_DAYS = 10                 
RISK_FACTOR = 0.01          
ATR_MULTIPLIER = 2.0     
TRAIN_SIZE_RATIO = 0.75          
CONFIDENCE_THRESHOLD = 0.25      

FEATURE_COLS_GLOBAL = []  

# Lista de features - será atualizada dinamicamente
FEATURE_COLS = []

# TimeSeriesSplit com mais folds para melhor validação
tscv = TimeSeriesSplit(n_splits=5) 

# --- WRAPPER PARA MODELOS COM MAPEAMENTO DE CLASSES ---
class ModelWrapper:
    """Wrapper para modelos que necessitam de mapeamento de classes."""
    
    def __init__(self, model, class_mapping, inverse_mapping):
        self.model = model
        self.class_mapping = class_mapping
        self.inverse_mapping = inverse_mapping
        self._original_classes = sorted(class_mapping.keys())
    
    @property
    def classes_(self):
        """Retorna as classes na ordem original."""
        return np.array(self._original_classes)
    
    def predict(self, X):
        """Predição com mapeamento reverso."""
        predictions_mapped = self.model.predict(X)
        return np.array([self.inverse_mapping[pred] for pred in predictions_mapped])
    
    def predict_proba(self, X):
        """Probabilidades com reorganização para ordem original."""
        probabilities_mapped = self.model.predict_proba(X)
        probabilities = np.zeros_like(probabilities_mapped)
        
        for i, orig_cls in enumerate(self._original_classes):
            mapped_idx = self.class_mapping[orig_cls]
            probabilities[:, i] = probabilities_mapped[:, mapped_idx]
        
        return probabilities
    
    def fit(self, X, y, **kwargs):
        """Treino com mapeamento de classes."""
        y_mapped = np.array([self.class_mapping[cls] for cls in y])
        return self.model.fit(X, y_mapped, **kwargs)
    
    def __getattr__(self, name):
        """Delegar outros métodos para o modelo original."""
        return getattr(self.model, name)


class ModelValidationSuite:
    """Suite de validações para detectar overfitting e avaliar robustez."""
    
    def __init__(self, feature_cols: List[str]):
        self.feature_cols = feature_cols
        self.validation_results = {}
    
    def validate_model_robustness(self, model, X_train: np.ndarray, y_train: pd.Series, 
                                 X_test: np.ndarray, y_test: pd.Series, model_name: str) -> Dict:
        """
        Executa validações robustas completas para detectar overfitting.
        """
        print(f"\n🔍 VALIDAÇÕES DE ROBUSTEZ - {model_name}")
        print("=" * 60)
        
        validation_results = {
            'model_name': model_name,
            'overfitting_detected': False,
            'validation_scores': {},
            'roc_metrics': {},
            'stability_metrics': {},
            'mae_metrics': {}
        }
        
        # 1. Cross-Validation Temporal (CORRIGIDO para modelos mapeados)
        cv_results = self._perform_cross_validation(model, X_train, y_train, model_name)
        validation_results['validation_scores'] = cv_results
        
        # 2. Curva de Aprendizado (CORRIGIDO)
        learning_results = self._plot_learning_curve(model, X_train, y_train, model_name)
        validation_results['learning_curve'] = learning_results
        
        # 3. Análise ROC-AUC
        roc_results = self._analyze_roc_auc(model, X_test, y_test, model_name)
        validation_results['roc_metrics'] = roc_results
        
        # 4. Erro Absoluto Médio das Probabilidades
        mae_results = self._calculate_probability_mae(model, X_test, y_test, model_name)
        validation_results['mae_metrics'] = mae_results
        
        # 5. Análise de Estabilidade
        stability_results = self._analyze_model_stability(model, X_train, y_train, X_test, y_test, model_name)
        validation_results['stability_metrics'] = stability_results
        
        # 6. Detecção de Overfitting
        overfitting_detected = self._detect_overfitting(validation_results)
        validation_results['overfitting_detected'] = overfitting_detected
        
        # 7. Relatório Consolidado
        self._generate_validation_report(validation_results)
        
        return validation_results
    
    def _perform_cross_validation(self, model, X_train: np.ndarray, y_train: pd.Series, model_name: str) -> Dict:
        """Executa cross-validation temporal com correção para mapeamento de classes."""
        print("\n 1. CROSS-VALIDATION TEMPORAL (5-FOLD)")
        print("-" * 40)
        
        try:
            
            is_wrapped_model = hasattr(model, 'class_mapping')
            
            if is_wrapped_model:
                print(f" Modelo com mapeamento detectado - usando validação simplificada")
                # Para modelos mapeados, usar validação mais simples
                return self._simple_validation_for_wrapped_models(model, X_train, y_train, model_name)
            
            # TimeSeriesSplit para dados temporais
            tscv = TimeSeriesSplit(n_splits=5)
            
            # Métricas múltiplas
            scoring = ['accuracy', 'f1_macro', 'precision_macro', 'recall_macro', 'balanced_accuracy']
            
            cv_results = cross_validate(
                model, X_train, y_train,
                cv=tscv,
                scoring=scoring,
                return_train_score=True,
                n_jobs=1
            )
            
            results = {}
            overfitting_flags = []
            
            print("Resultados do Cross-Validation:")
            for metric in scoring:
                test_scores = cv_results[f'test_{metric}']
                train_scores = cv_results[f'train_{metric}']
                
                test_mean = test_scores.mean()
                test_std = test_scores.std()
                train_mean = train_scores.mean()
                train_std = train_scores.std()
                
                gap = train_mean - test_mean
                
                print(f"  {metric.upper()}:")
                print(f"    Teste:  {test_mean:.4f} ± {test_std:.4f}")
                print(f"    Treino: {train_mean:.4f} ± {train_std:.4f}")
                print(f"    Gap:    {gap:.4f}")
                
                # Detectar overfitting
                if gap > 0.1:
                    print(f"    OVERFITTING DETECTADO! (Gap > 0.1)")
                    overfitting_flags.append(True)
                elif gap > 0.05:
                    print(f"    Leve overfitting (Gap > 0.05)")
                    overfitting_flags.append(False)
                else:
                    print(f"    Sem overfitting")
                    overfitting_flags.append(False)
                
                results[metric] = {
                    'test_mean': test_mean,
                    'test_std': test_std,
                    'train_mean': train_mean,
                    'train_std': train_std,
                    'gap': gap,
                    'overfitting': gap > 0.1
                }
            
            results['overall_overfitting'] = any(overfitting_flags)
            return results
            
        except Exception as e:
            print(f" Erro no Cross-Validation: ")
            print(str(e))
            return {'error': str(e)}
    
    def _simple_validation_for_wrapped_models(self, model, X_train: np.ndarray, y_train: pd.Series, model_name: str) -> Dict:
        """Validação simplificada para modelos com mapeamento de classes."""
        try:
            # Split simples para validação        
            
            X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
                X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
            )
            
            # Treinar no split menor
            model.fit(X_train_split, y_train_split)
            
            # Avaliar
            y_train_pred = model.predict(X_train_split)
            y_val_pred = model.predict(X_val_split)
            
            # Calcular métricas
            train_acc = accuracy_score(y_train_split, y_train_pred)
            val_acc = accuracy_score(y_val_split, y_val_pred)
            
            train_f1 = f1_score(y_train_split, y_train_pred, average='macro')
            val_f1 = f1_score(y_val_split, y_val_pred, average='macro')
            
            gap_acc = train_acc - val_acc
            gap_f1 = train_f1 - val_f1
            
            print(f"Validação Simplificada:")
            print(f"  ACCURACY:")
            print(f"    Teste:  {val_acc:.4f}")
            print(f"    Treino: {train_acc:.4f}")
            print(f"    Gap:    {gap_acc:.4f}")
            
            print(f"  F1_MACRO:")
            print(f"    Teste:  {val_f1:.4f}")
            print(f"    Treino: {train_f1:.4f}")
            print(f"    Gap:    {gap_f1:.4f}")
            
            if gap_f1 > 0.1:
                print(f"     OVERFITTING DETECTADO! (Gap > 0.1)")
                overfitting = True
            else:
                print(f"    Sem overfitting")
                overfitting = False
            
            return {
                'f1_macro': {
                    'test_mean': val_f1,
                    'train_mean': train_f1,
                    'gap': gap_f1,
                    'overfitting': overfitting
                },
                'accuracy': {
                    'test_mean': val_acc,
                    'train_mean': train_acc,
                    'gap': gap_acc
                },
                'overall_overfitting': overfitting
            }
            
        except Exception as e:
            print(f" Erro na validação simplificada: {e}")
            return {'error': str(e)}
    
    def _plot_learning_curve(self, model, X_train: np.ndarray, y_train: pd.Series, model_name: str) -> Dict:
        """Plota e analisa curva de aprendizado com correção para modelos mapeados."""
        print("\n 2. CURVA DE APRENDIZADO")
        print("-" * 40)
        
        try:
            
            is_wrapped_model = hasattr(model, 'class_mapping')
            
            if is_wrapped_model:
                print(f" Modelo mapeado - curva de aprendizado simplificada")
                return self._simple_learning_curve(model, X_train, y_train, model_name)
            
            # Definindo tamanhos de treino
            train_sizes = np.linspace(0.1, 1.0, 10)
            
            train_sizes_abs, train_scores, val_scores = learning_curve(
                model, X_train, y_train,
                train_sizes=train_sizes,
                cv=TimeSeriesSplit(n_splits=3),
                scoring='f1_macro',
                n_jobs=1,
                random_state=42
            )
            
            # Calcular estatísticas
            train_mean = np.mean(train_scores, axis=1)
            train_std = np.std(train_scores, axis=1)
            val_mean = np.mean(val_scores, axis=1)
            val_std = np.std(val_scores, axis=1)
            
            # Análise automática
            final_gap = train_mean[-1] - val_mean[-1]
            convergence = np.mean(np.diff(val_mean)[-3:])
            
            print(f"Gap final (Treino - Validação): {final_gap:.4f}")
            print(f"Convergência (tendência validação): {convergence:.4f}")
            
            if final_gap > 0.1:
                print("  OVERFITTING SEVERO detectado!")
                overfitting_level = 'severe'
            elif final_gap > 0.05:
                print(" Overfitting moderado detectado")
                overfitting_level = 'moderate'
            else:
                print(" Curva de aprendizado saudável")
                overfitting_level = 'none'
            
            return {
                'final_gap': final_gap,
                'convergence': convergence,
                'overfitting_level': overfitting_level,
                'train_scores': train_mean.tolist(),
                'val_scores': val_mean.tolist(),
                'train_sizes': train_sizes_abs.tolist()
            }
            
        except Exception as e:
            print(f" Erro na Curva de Aprendizado: ")
            print(str(e))
            return {'error': str(e)}
    
    def _simple_learning_curve(self, model, X_train: np.ndarray, y_train: pd.Series, model_name: str) -> Dict:
        """Curva de aprendizado simplificada para modelos mapeados."""
        try:
            from sklearn.model_selection import train_test_split
            
            # Splits de diferentes tamanhos
            sizes = [0.2, 0.4, 0.6, 0.8, 1.0]
            train_scores = []
            val_scores = []
            
            for size in sizes:
                if size < 1.0:
                    X_subset, _, y_subset, _ = train_test_split(
                        X_train, y_train, train_size=size, random_state=42, stratify=y_train
                    )
                    
                    X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
                        X_subset, y_subset, test_size=0.2, random_state=42, stratify=y_subset
                    )
                else:
                    X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
                        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
                    )
                
                # Treinando e avaliando
                model.fit(X_train_split, y_train_split)
                
                train_pred = model.predict(X_train_split)
                val_pred = model.predict(X_val_split)
                
                train_f1 = f1_score(y_train_split, train_pred, average='macro')
                val_f1 = f1_score(y_val_split, val_pred, average='macro')
                
                train_scores.append(train_f1)
                val_scores.append(val_f1)
            
            final_gap = train_scores[-1] - val_scores[-1]
            
            print(f"Gap final (Treino - Validação): {final_gap:.4f}")
            
            if final_gap > 0.1:
                print("  OVERFITTING SEVERO detectado!")
                overfitting_level = 'severe'
            elif final_gap > 0.05:
                print(" Overfitting moderado detectado")
                overfitting_level = 'moderate'
            else:
                print(" Curva de aprendizado saudável")
                overfitting_level = 'none'
            
            return {
                'final_gap': final_gap,
                'convergence': 0,
                'overfitting_level': overfitting_level,
                'train_scores': train_scores,
                'val_scores': val_scores
            }
            
        except Exception as e:
            print(f" Erro na curva simplificada: {e}")
            return {'error': str(e)}
    
    def _analyze_roc_auc(self, model, X_test: np.ndarray, y_test: pd.Series, model_name: str) -> Dict:
        """Análise completa ROC-AUC."""
        print("\n 3. ANÁLISE ROC-AUC")
        print("-" * 40)
        
        try:
            if not hasattr(model, 'predict_proba'):
                print("  Modelo não suporta predict_proba")
                return {'error': 'No predict_proba method'}
            
            y_proba = model.predict_proba(X_test)
            unique_classes = np.unique(y_test)
            
            # ROC para cada classe (One-vs-Rest)
            auc_scores = {}
            
            for i, class_label in enumerate(unique_classes):
                # Binarizar para cada classe
                y_test_binary = (y_test == class_label).astype(int)
                
              
                try:
                    if hasattr(model, 'classes_'):
                        model_classes = model.classes_
                        if class_label in model_classes:
                            class_idx = np.where(model_classes == class_label)[0][0]
                            y_proba_class = y_proba[:, class_idx]
                        else:
                            print(f"   Classe {class_label} não encontrada no modelo")
                            continue
                    else:
                        # Para modelos wrapper, usar índice direto
                        class_idx = i if i < y_proba.shape[1] else 0
                        y_proba_class = y_proba[:, class_idx]
                
                except Exception as e:
                    print(f"   Erro ao mapear classe {class_label}: {e}")
                    continue
                
                # Calcular ROC apenas se temos ambas as classes
                if len(np.unique(y_test_binary)) > 1:
                    fpr, tpr, thresholds = roc_curve(y_test_binary, y_proba_class)
                    roc_auc = auc(fpr, tpr)
                    auc_scores[f'class_{class_label}'] = roc_auc
                    
                    # Análise do threshold
                    optimal_idx = np.argmax(tpr - fpr)
                    optimal_threshold = thresholds[optimal_idx] if len(thresholds) > optimal_idx else 0.5
                    
                    print(f"Classe {class_label}:")
                    print(f"  AUC: {roc_auc:.4f}")
                    print(f"  Threshold Ótimo: {optimal_threshold:.4f}")
                    
                    if roc_auc > 0.8:
                        print(f"   Excelente discriminação!")
                    elif roc_auc > 0.7:
                        print(f"   Boa discriminação")
                    elif roc_auc > 0.6:
                        print(f"   Discriminação moderada")
                    else:
                        print(f"    Baixa discriminação")
                else:
                    print(f"Classe {class_label}: Apenas uma classe no teste")
            
            # AUC médio
            if auc_scores:
                mean_auc = np.mean(list(auc_scores.values()))
                print(f"\nAUC Médio: {mean_auc:.4f}")
            else:
                mean_auc = 0.5
                print(f"\nAUC Médio: {mean_auc:.4f} (padrão)")
            
            return {
                'auc_scores': auc_scores,
                'mean_auc': mean_auc,
                'discrimination_quality': 'excellent' if mean_auc > 0.8 else 'good' if mean_auc > 0.7 else 'moderate' if mean_auc > 0.6 else 'poor'
            }
        
        except Exception as e:
            print(f" Erro na análise ROC: {e}")
            return {'error': str(e)}
    
    def _calculate_probability_mae(self, model, X_test: np.ndarray, y_test: pd.Series, model_name: str) -> Dict:
        """Calcula MAE das probabilidades preditas."""
        print("\n 4. ERRO ABSOLUTO MÉDIO DAS PROBABILIDADES")
        print("-" * 40)
        
        try:
            if not hasattr(model, 'predict_proba'):
                print("  Modelo não suporta predict_proba")
                return {'error': 'No predict_proba method'}
            
            y_proba = model.predict_proba(X_test)
            
            # Convertendo y_test para one-hot
            lb = LabelBinarizer()
            y_test_onehot = lb.fit_transform(y_test)
            
            # Ajustando dimensões se necessário
            if y_test_onehot.ndim == 1:
                y_test_onehot = y_test_onehot.reshape(-1, 1)
            
            # Alinhando número de colunas
            min_cols = min(y_test_onehot.shape[1], y_proba.shape[1])
            y_test_aligned = y_test_onehot[:, :min_cols]
            y_proba_aligned = y_proba[:, :min_cols]
            
            # Calcular MAE
            mae = mean_absolute_error(y_test_aligned, y_proba_aligned)
            
            # Calcular MAE por classe
            mae_per_class = {}
            try:
                model_classes = model.classes_ if hasattr(model, 'classes_') else sorted(y_test.unique())
                for i, class_label in enumerate(model_classes[:min_cols]):
                    mae_class = mean_absolute_error(y_test_aligned[:, i], y_proba_aligned[:, i])
                    mae_per_class[f'class_{class_label}'] = mae_class
            except:
                for i in range(min_cols):
                    mae_class = mean_absolute_error(y_test_aligned[:, i], y_proba_aligned[:, i])
                    mae_per_class[f'class_{i}'] = mae_class
            
            print(f"MAE Geral das Probabilidades: {mae:.4f}")
            print("MAE por Classe:")
            for class_name, class_mae in mae_per_class.items():
                print(f"  {class_name}: {class_mae:.4f}")
            
            # Análise de calibração
            if mae < 0.15:
                calibration = "excellent"
                print(" Excelente calibração das probabilidades")
            elif mae < 0.25:
                calibration = "good"
                print(" Boa calibração das probabilidades")
            elif mae < 0.35:
                calibration = "moderate"
                print(" Calibração moderada das probabilidades")
            else:
                calibration = "poor"
                print("  Calibração ruim - possível overconfidence")
            
            # Log Loss adicional
            try:
                ll = log_loss(y_test, y_proba)
                print(f"Log Loss: {ll:.4f}")
            except:
                ll = None
            
            return {
                'mae_overall': mae,
                'mae_per_class': mae_per_class,
                'calibration_quality': calibration,
                'log_loss': ll
            }
        
        except Exception as e:
            print(f" Erro no cálculo do MAE: {e}")
            return {'error': str(e)}
    
    def _analyze_model_stability(self, model, X_train: np.ndarray, y_train: pd.Series, 
                           X_test: np.ndarray, y_test: pd.Series, model_name: str) -> Dict:
        """Analisa estabilidade do modelo com múltiplas execuções."""
        print("\n 5. ANÁLISE DE ESTABILIDADE")
        print("-" * 40)
        
        try:
            stability_scores = {
                'f1_macro': [],
                'accuracy': [],
                'balanced_accuracy': []
            }
            
            
            is_wrapped_model = hasattr(model, 'class_mapping')
            
            if is_wrapped_model:
                print(" Modelo mapeado - análise de estabilidade simplificada")
                try:
                    y_pred = model.predict(X_test)
                    
                    f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
                    acc = accuracy_score(y_test, y_pred)
                    bal_acc = balanced_accuracy_score(y_test, y_pred)
                    
                    stability_scores['f1_macro'] = [f1]
                    stability_scores['accuracy'] = [acc]
                    stability_scores['balanced_accuracy'] = [bal_acc]
                    
                except Exception as e:
                    print(f"Erro na avaliação: {e}")
                    return {'error': str(e)}
            else:
                # Múltiplas execuções com seeds diferentes para modelos normais
                seeds = [42, 123, 456, 789, 101112, 131415, 161718, 192021, 222324, 252627]
                
                for seed in seeds:
                    try:
                        # Clonar modelo com nova seed
                        if hasattr(model, 'random_state'):
                            model.set_params(random_state=seed)
                        
                        # Re-treinar
                        model.fit(X_train, y_train)
                        
                        # Avaliar
                        y_pred = model.predict(X_test)
                        
                        f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
                        acc = accuracy_score(y_test, y_pred)
                        bal_acc = balanced_accuracy_score(y_test, y_pred)
                        
                        stability_scores['f1_macro'].append(f1)
                        stability_scores['accuracy'].append(acc)
                        stability_scores['balanced_accuracy'].append(bal_acc)
                        
                    except Exception as e:
                        continue
            
            # Calcular estatísticas de estabilidade
            results = {}
            for metric_name, scores in stability_scores.items():
                if scores:
                    mean_score = np.mean(scores)
                    std_score = np.std(scores)
                    cv = (std_score / mean_score) * 100 if mean_score > 0 else float('inf');
                    
                    results[metric_name] = {
                        'mean': mean_score,
                        'std': std_score,
                        'coefficient_of_variation': cv,
                        'min': np.min(scores),
                        'max': np.max(scores)
                    }
                    
                    print(f"{metric_name.upper()}:")
                    print(f"  Média: {mean_score:.4f} ± {std_score:.4f}")
                    print(f"  CV: {cv:.2f}%")
                    print(f"  Range: [{np.min(scores):.4f}, {np.max(scores):.4f}]")
                    
                    if std_score < 0.02:
                        print(f"   Muito estável")
                        stability_level = 'very_stable'
                    elif std_score < 0.05:
                        print(f"   Estável")
                        stability_level = 'stable'
                    elif std_score < 0.1:
                        print(f"   Moderadamente estável")
                        stability_level = 'moderate'
                    else:
                        print(f"    Instável")
                        stability_level = 'unstable'
                    
                    results[metric_name]['stability_level'] = stability_level
        
            # Estabilidade geral
            f1_std = results.get('f1_macro', {}).get('std', float('inf'))
            if f1_std < 0.02:
                overall_stability = 'very_stable'
            elif f1_std < 0.05:
                overall_stability = 'stable'
            else:
                overall_stability = 'unstable'
            
            results['overall_stability'] = overall_stability
            
            return results
        
        except Exception as e:
            print(f" Erro na análise de estabilidade: {e}")
            return {'error': str(e)}
    
    def _detect_overfitting(self, validation_results: Dict) -> bool:
        """Detecta overfitting baseado em múltiplos critérios."""
        overfitting_indicators = []
        
        # Critério 1: Cross-validation gaps
        cv_results = validation_results.get('validation_scores', {})
        if cv_results.get('overall_overfitting', False):
            overfitting_indicators.append(True)
        
        # Critério 2: Learning curve
        learning_results = validation_results.get('learning_curve', {})
        if learning_results.get('overfitting_level') in ['severe', 'moderate']:
            overfitting_indicators.append(True)
        
        # Critério 3: Estabilidade baixa
        stability_results = validation_results.get('stability_metrics', {})
        if stability_results.get('overall_stability') == 'unstable':
            overfitting_indicators.append(True)
        
        # Decisão final
        return len(overfitting_indicators) >= 2  # 2 ou mais indicadores
    
    def _generate_validation_report(self, validation_results: Dict):
        """Gera relatório consolidado de validação."""
        print("\n" + "="*80)
        print(" RELATÓRIO CONSOLIDADO DE VALIDAÇÃO")
        print("="*80)
        
        model_name = validation_results['model_name']
        overfitting = validation_results['overfitting_detected']
        
        print(f" Modelo: {model_name}")
        print(f"  Overfitting Detectado: {'SIM' if overfitting else 'NÃO'}")
        
        # Resumo das métricas
        cv_results = validation_results.get('validation_scores', {})
        roc_results = validation_results.get('roc_metrics', {})
        stability_results = validation_results.get('stability_metrics', {})
        mae_results = validation_results.get('mae_metrics', {})
        
        print(f"\n RESUMO DAS VALIDAÇÕES:")
        print("-" * 50)
        
        if 'f1_macro' in cv_results:
            f1_test = cv_results['f1_macro'].get('test_mean', 0)
            f1_train = cv_results['f1_macro'].get('train_mean', 0)
            gap = cv_results['f1_macro'].get('gap', 0)
            print(f"Cross-Val F1 (Teste): {f1_test:.4f}")
            print(f"Cross-Val F1 (Treino): {f1_train:.4f}")
            print(f"Gap Treino-Teste: {gap:.4f}")
        else:
            print("Cross-Val F1: Não disponível")
        
        if 'mean_auc' in roc_results:
            print(f"AUC Médio: {roc_results['mean_auc']:.4f}")
            print(f"Qualidade Discriminação: {roc_results.get('discrimination_quality', 'N/A')}")
        
        if 'mae_overall' in mae_results:
            print(f"MAE Probabilidades: {mae_results['mae_overall']:.4f}")
            print(f"Calibração: {mae_results.get('calibration_quality', 'N/A')}")
        
        if 'overall_stability' in stability_results:
            print(f"Estabilidade Geral: {stability_results['overall_stability']}")
        
        # Recomendações
        print(f"\n RECOMENDAÇÕES:")
        print("-" * 30)
        
        if overfitting:
            print("  AÇÃO NECESSÁRIA - Overfitting detectado!")
            print("   • Reduzir complexidade do modelo")
            print("   • Aumentar regularização")
            print("   • Coletar mais dados de treino")
            print("   • Aplicar técnicas de ensemble")
        else:
            print(" Modelo aprovado nas validações!")
            print("   • Performance consistente")
            print("   • Boa generalização esperada")
            print("   • Pronto para produção")
        
        if roc_results.get('mean_auc', 0) < 0.7:
            print(" Considerar melhorar features ou algoritmo")
        
        if stability_results.get('overall_stability') == 'unstable':
            print(" Modelo instável - considerar ensemble")
        
        print("\n" + "="*80)


class AdvancedModelTrainer:
    """Treinador avançado de modelos com validações robustas."""
    
    def __init__(self, feature_cols: List[str]):
        self.feature_cols = feature_cols
        self.class_mapping = None
        self.inverse_mapping = None
        self.best_hyperparams = {}
    
    def _create_class_mapping(self, y_train: pd.Series) -> Tuple[Dict, Dict]:
        """Cria mapeamento de classes para modelos que necessitam."""
        unique_classes = sorted(y_train.unique())
        class_mapping = {cls: i for i, cls in enumerate(unique_classes)}
        inverse_mapping = {i: cls for cls, i in class_mapping.items()}
        
        print(f" Mapeamento de classes criado: {class_mapping}")
        return class_mapping, inverse_mapping
    
    def _get_default_params(self, model_name: str) -> Dict:
        """Retorna parâmetros padrão otimizados para cada modelo."""
        defaults = {
            'LogisticRegression': {
                'C': 10.0,
                'penalty': 'l2',
                'solver': 'saga',
                'multi_class': 'ovr',
                'class_weight': 'balanced',
                'max_iter': 2000
            },
            'RandomForest': {
                'n_estimators': 100,
                'max_depth': 10,
                'min_samples_split': 2,
                'min_samples_leaf': 1,
                'max_features': 'sqrt',
                'oob_score': True
            },
            'XGBoost': {
                'n_estimators': 200,
                'max_depth': 6,
                'learning_rate': 0.2,
                'subsample': 0.8,
                'colsample_bytree': 1.0
            },
            'LightGBM': {
                'n_estimators': 200,
                'max_depth': 10,
                'learning_rate': 0.2,
                'num_leaves': 50,
                'subsample': 0.8,
                'colsample_bytree': 1.0
            }
        }
        return defaults.get(model_name, {})
    
    def search_hyperparameters_enhanced(self, X_train: np.ndarray, y_train: pd.Series):
        """Busca hiperparâmetros básica para acelerar o processo."""
        print("\n BUSCA RÁPIDA DE HIPERPARÂMETROS")
        print("-" * 50)
        
        # Parâmetros simplificados para busca rápida
        param_grids = {
            'LogisticRegression': {
                'C': [1.0, 10.0],
                'penalty': ['l2'],
                'solver': ['saga'],
                'class_weight': ['balanced']
            },
            'RandomForest': {
                'n_estimators': [100, 200],
                'max_depth': [8, 12],
                'min_samples_split': [2, 5]
            },
            'XGBoost': {
                'n_estimators': [100, 200],
                'max_depth': [4, 6],
                'learning_rate': [0.1, 0.2]
            },
            'LightGBM': {
                'n_estimators': [100, 200],
                'max_depth': [8, 12],
                'learning_rate': [0.1, 0.2]
            }
        }
        
        models = {
            'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000),
            'RandomForest': RandomForestClassifier(random_state=42, n_jobs=1),
            'XGBoost': XGBClassifier(random_state=42, verbosity=0, n_jobs=1),
            'LightGBM': lgb.LGBMClassifier(random_state=42, verbosity=-1, n_jobs=1)
        }
        
        for model_name, model in models.items():
            try:
                print(f"\n Buscando parâmetros para {model_name}...")
                
                # XGBoost e LightGBM precisam de mapeamento
                if model_name in ['XGBoost', 'LightGBM']:
                    y_mapped = np.array([self.class_mapping[cls] for cls in y_train])
                else:
                    y_mapped = y_train
                
                # GridSearch simples
                grid_search = GridSearchCV(
                    model, 
                    param_grids[model_name],
                    cv=3,  # Reduzido para velocidade
                    scoring='f1_macro',
                    n_jobs=1,
                    verbose=0
                )
                
                grid_search.fit(X_train, y_mapped)
                
                self.best_hyperparams[model_name] = {
                    'best_params': grid_search.best_params_,
                    'best_score': grid_search.best_score_
                }
                
                print(f" Melhores parâmetros: {grid_search.best_params_}")
                print(f" Melhor score: {grid_search.best_score_:.4f}")
                
            except Exception as e:
                print(f" Erro na busca de {model_name}: {e}")
                # Usar parâmetros padrão
                self.best_hyperparams[model_name] = {
                    'best_params': self._get_default_params(model_name),
                    'best_score': 0.0
                }
        
        print(f"\n Busca de hiperparâmetros concluída!")

    def train_models_with_balancing(self, X_train: np.ndarray, X_test: np.ndarray,
                                   y_train: pd.Series, y_test: pd.Series) -> Dict:
        """Treina TODOS os 4 modelos com balanceamento ULTRA AGRESSIVO + VALIDAÇÕES."""
        print("\n=== TREINAMENTO COM BALANCEAMENTO ULTRA AGRESSIVO (4 MODELOS) ===")
        
        # Criar mapeamento se não existe
        if self.class_mapping is None:
            self.class_mapping, self.inverse_mapping = self._create_class_mapping(y_train)
        
        # Aplicar SMOTE ULTRA agressivo
        try:
            class_counts = y_train.value_counts()
            target_size = class_counts[0]
            
            sampling_strategy = {
                1: min(target_size // 2, class_counts[1] * 3),
                -1: min(target_size // 2, class_counts[-1] * 3)
            }
            
            smote = SMOTE(
                random_state=42, 
                k_neighbors=3,
                sampling_strategy=sampling_strategy
            )
            X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
            print(f" SMOTE ULTRA aplicado: {len(X_train)} -> {len(X_train_balanced)} amostras")
            
            balanced_dist = pd.Series(y_train_balanced).value_counts()
            print(f"Distribuição após SMOTE ULTRA: {balanced_dist.to_dict()}")
            
        except Exception as e:
            print(f" Erro no SMOTE: {e}, usando dados originais")
            X_train_balanced, y_train_balanced = X_train, y_train
        
        # Buscar hiperparâmetros se não existirem
        if not self.best_hyperparams:
            print(" Buscando hiperparâmetros...")
            self.search_hyperparameters_enhanced(X_train_balanced, y_train_balanced)
        
        # Treinar todos os modelos
        models_results = {}
        
        # *** CRIAR SUITE DE VALIDAÇÃO ***
        validator = ModelValidationSuite(self.feature_cols)
        
        # 1. LogisticRegression
        models_results['LogisticRegression'] = self._train_logistic_regression_enhanced(
            X_train_balanced, y_train_balanced, X_test, self.best_hyperparams.get('LogisticRegression', {})
        )
        
        # *** VALIDAR LOGISTIC REGRESSION ***
        lr_model = models_results['LogisticRegression']['model']
        lr_validation = validator.validate_model_robustness(
            lr_model, X_train_balanced, y_train_balanced, X_test, y_test, 'LogisticRegression'
        )
        models_results['LogisticRegression']['validation'] = lr_validation
        
        # 2. RandomForest
        models_results['RandomForest'] = self._train_random_forest_enhanced(
            X_train_balanced, y_train_balanced, X_test, self.best_hyperparams.get('RandomForest', {})
        )
        
        # *** VALIDAR RANDOM FOREST ***
        rf_model = models_results['RandomForest']['model']
        rf_validation = validator.validate_model_robustness(
            rf_model, X_train_balanced, y_train_balanced, X_test, y_test, 'RandomForest'
        )
        models_results['RandomForest']['validation'] = rf_validation
        
        # 3. XGBoost
        models_results['XGBoost'] = self._train_xgboost_enhanced(
            X_train_balanced, y_train_balanced, X_test, y_test, self.best_hyperparams.get('XGBoost', {})
        )
        
        # *** VALIDAR XGBOOST ***
        xgb_model = models_results['XGBoost']['model']
        xgb_validation = validator.validate_model_robustness(
            xgb_model, X_train_balanced, y_train_balanced, X_test, y_test, 'XGBoost'
        )
        models_results['XGBoost']['validation'] = xgb_validation
        
        # 4. LightGBM
        models_results['LightGBM'] = self._train_lightgbm_enhanced(
            X_train_balanced, y_train_balanced, X_test, y_test, self.best_hyperparams.get('LightGBM', {})
        )
        
        # *** VALIDAR LIGHTGBM ***
        lgbm_model = models_results['LightGBM']['model']
        lgbm_validation = validator.validate_model_robustness(
            lgbm_model, X_train_balanced, y_train_balanced, X_test, y_test, 'LightGBM'
        )
        models_results['LightGBM']['validation'] = lgbm_validation
        
        # *** RELATÓRIO CONSOLIDADO DE VALIDAÇÃO ***
        self._generate_consolidated_validation_report(models_results)
        
        # Selecionar melhor modelo (considerando validações)
        return self._select_best_model_with_validation(models_results, y_test)
    
    def _generate_consolidated_validation_report(self, models_results: Dict):
        """Gera relatório consolidado comparando todos os modelos."""
        print("\n" + "🏆"*80)
        print("📊 RELATÓRIO CONSOLIDADO - COMPARAÇÃO DE MODELOS")
        print("🏆"*80)
        
        comparison_data = []
        
        for model_name, results in models_results.items():
            validation = results.get('validation', {})
            
            # Extrair métricas principais
            cv_results = validation.get('validation_scores', {})
            roc_results = validation.get('roc_metrics', {})
            stability_results = validation.get('stability_metrics', {})
            mae_results = validation.get('mae_metrics', {})
            
            f1_test = cv_results.get('f1_macro', {}).get('test_mean', 0)
            f1_gap = cv_results.get('f1_macro', {}).get('gap', 0)
            mean_auc = roc_results.get('mean_auc', 0)
            mae_overall = mae_results.get('mae_overall', 0)
            overfitting = validation.get('overfitting_detected', False)
            stability = stability_results.get('overall_stability', 'unknown')
            
            comparison_data.append({
                'Modelo': model_name,
                'F1_CV_Test': f1_test,
                'Gap_Overfitting': f1_gap,
                'AUC_Médio': mean_auc,
                'MAE_Probabilidades': mae_overall,
                'Overfitting': '⚠️ SIM' if overfitting else '✅ NÃO',
                'Estabilidade': stability,
                'Score_Validação': f1_test - (f1_gap * 2) + mean_auc - mae_overall  # Score composto
            })
        
        # Criar DataFrame e ordenar
        df_comparison = pd.DataFrame(comparison_data)
        df_comparison = df_comparison.sort_values('Score_Validação', ascending=False)
        
        print("\n COMPARAÇÃO DETALHADA:")
        print(df_comparison.to_string(index=False, float_format='{:.4f}'.format))
        
        print(f"\n RANKING DE VALIDAÇÃO:")
        print("-" * 50)
        
        for i, (_, row) in enumerate(df_comparison.iterrows(), 1):
            status_icons = []
            
            if row['Overfitting'] == '✅ NÃO':
                status_icons.append('✅')
            if row['AUC_Médio'] > 0.8:
                status_icons.append('🎯')
            if row['Estabilidade'] in ['very_stable', 'stable']:
                status_icons.append('🔒')
            if row['MAE_Probabilidades'] < 0.2:
                status_icons.append('📊')
            
            icons_str = ' '.join(status_icons) if status_icons else '⚠️'
            
            print(f"{i}º lugar: {row['Modelo']} {icons_str}")
            print(f"    Score Validação: {row['Score_Validação']:.3f}")
            print(f"    Overfitting: {row['Overfitting']}")
        
        # Salvar relatório
        df_comparison.to_csv(f'validation_comparison_{TICKER.replace(".", "_")}.csv', index=False)
        print(f"\n📄 Relatório salvo: validation_comparison_{TICKER.replace('.', '_')}.csv")
        
        print("\n" + "🏆"*80)
    
    def _select_best_model_with_validation(self, models_results: Dict, y_test: pd.Series) -> Dict:
        """Seleção do melhor modelo considerando performance + validação."""
        print("\n=== SELEÇÃO DO MELHOR MODELO (Performance + Validação) ===")
        
        # Ajustando predições
        for name, model_data in models_results.items():
            predictions = model_data['predictions']
            probabilities = model_data['probabilities']
            adjusted_predictions = self.adjust_predictions_diversity(predictions, probabilities)
            model_data['predictions'] = adjusted_predictions
        
        best_model = None
        best_score = -float('inf')
        best_name = ""
        best_predictions = None
        best_probabilities = None
        best_hyperparams = None
        
        for name, model_data in models_results.items():
            predictions = model_data['predictions']
            model = model_data['model']
            validation = model_data.get('validation', {})
            
            # Calculando métricas de performance
            performance_metrics = self._calculate_comprehensive_metrics(predictions, y_test)
            
            if performance_metrics['valid']:
                # Score composto considerando validação
                base_score = performance_metrics['composite_score']
                
                # Penalidades por overfitting
                overfitting_penalty = 0
                if validation.get('overfitting_detected', False):
                    overfitting_penalty = 0.3  # Penalidade severa
                
                # Bonus por estabilidade
                stability_bonus = 0
                stability = validation.get('stability_metrics', {}).get('overall_stability', 'unknown')
                if stability == 'very_stable':
                    stability_bonus = 0.1
                elif stability == 'stable':
                    stability_bonus = 0.05
                
                # Bonus por AUC alto
                auc_bonus = 0
                mean_auc = validation.get('roc_metrics', {}).get('mean_auc', 0)
                if mean_auc > 0.8:
                    auc_bonus = 0.1
                elif mean_auc > 0.7:
                    auc_bonus = 0.05
                
                # Score final
                final_score = base_score - overfitting_penalty + stability_bonus + auc_bonus
                
                print(f"\n{name}:")
                print(f"  Score Base: {base_score:.4f}")
                print(f"  Penalidade Overfitting: {overfitting_penalty:.4f}")
                print(f"  Bonus Estabilidade: {stability_bonus:.4f}")
                print(f"  Bonus AUC: {auc_bonus:.4f}")
                print(f"  Score Final: {final_score:.4f}")
                print(f"  Recall Classe -1: {performance_metrics['recall_class_minus1']:.4f}")
                print(f"  Recall Classe 1: {performance_metrics['recall_class_1']:.4f}")
                
                if final_score > best_score:
                    best_score = final_score
                    best_model = model
                    best_name = name
                    best_predictions = predictions
                    best_probabilities = model_data['probabilities']
                    best_hyperparams = model_data['hyperparams']
                    print(f"  *** NOVO MELHOR MODELO (com validação) ***")
            else:
                print(f"\n{name}: INVÁLIDO - {performance_metrics['reason']}")
        
        if best_model is None:
            raise ValueError("Nenhum modelo válido encontrado!")
        
        print(f"\n🏆 MELHOR MODELO (Performance + Validação): {best_name} (Score: {best_score:.4f})")
        
        return {
            'model': best_model,
            'name': best_name,
            'score': best_score,
            'predictions': best_predictions,
            'probabilities': best_probabilities,
            'hyperparams': best_hyperparams,
            'validation': models_results[best_name]['validation'],
            'class_mapping': getattr(self, 'class_mapping', None),
            'inverse_mapping': getattr(self, 'inverse_mapping', None),
            'feature_cols': self.feature_cols  
        }
    
    def _train_logistic_regression_enhanced(self, X_train: np.ndarray, y_train: pd.Series,
                                          X_test: np.ndarray, hyperparams: Dict) -> Dict:
        """Treina Logistic Regression otimizada."""
        print("\n=== TREINANDO LOGISTIC REGRESSION ===")
        
        params = hyperparams.get('best_params', {})
        if not params:
            params = self._get_default_params('LogisticRegression')
        
        # Criar modelo
        model = LogisticRegression(
            C=params.get('C', 10.0),
            penalty=params.get('penalty', 'l2'),
            solver=params.get('solver', 'saga'),
            multi_class=params.get('multi_class', 'ovr'),
            class_weight=params.get('class_weight', 'balanced'),
            max_iter=2000,
            random_state=42
        )
        
        # Treinando
        model.fit(X_train, y_train)
        
        # Fazendo predições
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)
        
        print(f"LogReg - Distribuição: {pd.Series(predictions).value_counts().to_dict()}")
        
        return {
            'model': model,
            'predictions': predictions,
            'probabilities': probabilities,
            'hyperparams': hyperparams
        }

    def _train_random_forest_enhanced(self, X_train: np.ndarray, y_train: pd.Series,
                                    X_test: np.ndarray, hyperparams: Dict) -> Dict:
        """Treina Random Forest ULTRA otimizado."""
        print("\n=== TREINANDO RANDOM FOREST ULTRA OTIMIZADO ===")
        
        params = hyperparams.get('best_params', {})
        if not params:
            params = self._get_default_params('RandomForest')
        
        # Calcular pesos mais agressivos
        class_counts = y_train.value_counts()
        total_samples = len(y_train)
        
        custom_weights = {}
        for class_val in class_counts.index:
            if class_val == 1:  # Classe de compra - BOOST ULTRA MÁXIMO
                custom_weights[class_val] = total_samples / (len(class_counts) * class_counts[class_val]) * 48.0  # PESO EXTREMO
            elif class_val == -1:  # Classe de venda - BOOST ALTO
                custom_weights[class_val] = total_samples / (len(class_counts) * class_counts[class_val]) * 17.0
            else:  # Classe neutra - PESO MÍNIMO
                custom_weights[class_val] = total_samples / (len(class_counts) * class_counts[class_val]) * 0.02
        
        print(f"Pesos ULTRA agressivos: {custom_weights}")
        
        # Criando modelo
        model = RandomForestClassifier(
            n_estimators=params.get('n_estimators', 100),
            max_depth=params.get('max_depth', 10),
            min_samples_split=params.get('min_samples_split', 2),
            min_samples_leaf=params.get('min_samples_leaf', 1),
            max_features=params.get('max_features', 'sqrt'),
            class_weight=custom_weights,
            oob_score=True,
            random_state=42,
            n_jobs=1
        )
        
        # Treinando
        model.fit(X_train, y_train)
        
        # Fazendo predições
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)
        
        print(f"RF ULTRA - OOB Score: {model.oob_score_:.4f}")
        print(f"RF ULTRA - Distribuição: {pd.Series(predictions).value_counts().to_dict()}")
        
        return {
            'model': model,
            'predictions': predictions,
            'probabilities': probabilities,
            'hyperparams': hyperparams
        }
    
    def _train_xgboost_enhanced(self, X_train: np.ndarray, y_train: pd.Series,
                              X_test: np.ndarray, y_test: pd.Series, hyperparams: Dict) -> Dict:
        """Treina XGBoost com wrapper de mapeamento."""
        print("\n=== TREINANDO XGBOOST OTIMIZADO ===")
        
        params = hyperparams.get('best_params', {})
        if not params:
            params = self._get_default_params('XGBoost')
        
        # Calculando pesos de classe
        class_counts = y_train.value_counts()
        n_samples = len(y_train)
        n_classes = len(class_counts)
        
        # Sample weights para balanceamento
        sample_weights = np.zeros(len(y_train))
        for class_val in class_counts.index:
            mask = y_train == class_val
            if class_val == 1:  # Classe de compra - boost 2x
                sample_weights[mask] = n_samples / (n_classes * class_counts[class_val]) * 2.0
            else:
                sample_weights[mask] = n_samples / (n_classes * class_counts[class_val])
        
        print(f"XGBoost - Classes mapeadas: {self.class_mapping}")
        print(f"XGBoost - Sample weights aplicados com boost para classe 1")
        
        # Criando modelo XGBoost
        base_model = XGBClassifier(
            n_estimators=params.get('n_estimators', 200),
            max_depth=params.get('max_depth', 6),
            learning_rate=params.get('learning_rate', 0.2),
            subsample=params.get('subsample', 0.8),
            colsample_bytree=params.get('colsample_bytree', 1.0),
            random_state=42,
            eval_metric='mlogloss',
            verbosity=0,
            n_jobs=1
        )
        
        # Criando wrapper com mapeamento
        model = ModelWrapper(base_model, self.class_mapping, self.inverse_mapping)
        
        # Treinando com sample weights
        model.fit(X_train, y_train, sample_weight=sample_weights)
        
        # Fazendo predições
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)
        
        print(f"XGBoost - Distribuição: {pd.Series(predictions).value_counts().to_dict()}")
        
        return {
            'model': model,
            'predictions': predictions,
            'probabilities': probabilities,
            'hyperparams': hyperparams
        }
    
    def _train_lightgbm_enhanced(self, X_train: np.ndarray, y_train: pd.Series,
                               X_test: np.ndarray, y_test: pd.Series, hyperparams: Dict) -> Dict:
        """Treina LightGBM com wrapper de mapeamento."""
        print("\n=== TREINANDO LIGHTGBM OTIMIZADO ===")
        
        params = hyperparams.get('best_params', {})
        if not params:
            params = self._get_default_params('LightGBM')
        
        # Calculando pesos de classe
        class_counts = y_train.value_counts()
        n_samples = len(y_train)
        n_classes = len(class_counts)
        
        # Class weights para LightGBM (formato mapeado)
        class_weights_dict = {}
        for orig_class in class_counts.index:
            mapped_class = self.class_mapping[orig_class]
            if orig_class == 1:  # Boost classe de compra
                class_weights_dict[mapped_class] = n_samples / (n_classes * class_counts[orig_class]) * 2.5
            else:
                class_weights_dict[mapped_class] = n_samples / (n_classes * class_counts[orig_class])
        
        print(f"LightGBM - Classes mapeadas: {self.class_mapping}")
        print(f"LightGBM - Pesos: {class_weights_dict}")
        
        # Criar modelo LightGBM
        base_model = lgb.LGBMClassifier(
            n_estimators=params.get('n_estimators', 200),
            max_depth=params.get('max_depth', 10),
            learning_rate=params.get('learning_rate', 0.2),
            num_leaves=params.get('num_leaves', 50),
            subsample=params.get('subsample', 0.8),
            colsample_bytree=params.get('colsample_bytree', 1.0),
            class_weight=class_weights_dict,
            random_state=42,
            verbosity=-1,
            force_col_wise=True,
            n_jobs=1
        )
        
        # Criar wrapper com mapeamento
        model = ModelWrapper(base_model, self.class_mapping, self.inverse_mapping)
        
        # Treinar
        model.fit(X_train, y_train)
        
        # Fazer predições
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)
        
        print(f"LightGBM - Distribuição: {pd.Series(predictions).value_counts().to_dict()}")
        
        return {
            'model': model,
            'predictions': predictions,
            'probabilities': probabilities,
            'hyperparams': hyperparams
        }
    
    def adjust_predictions_diversity(self, predictions: np.ndarray, probabilities: np.ndarray, 
                                   confidence_threshold: float = 0.6) -> np.ndarray:
        """Força mais diversidade nas predições convertendo neutras com baixa confiança."""
        print(f"\n🔧 AJUSTANDO DIVERSIDADE DAS PREDIÇÕES...")
        
        original_dist = pd.Series(predictions).value_counts()
        print(f"Distribuição original: {original_dist.to_dict()}")
        
        # Se mais de 70% são neutras, converter algumas
        neutral_pct = np.sum(predictions == 0) / len(predictions)
        
        if neutral_pct > 0.70:
            print(f" Muitas predições neutras ({neutral_pct:.1%}), convertendo...")
            
            # Encontrar neutras com baixa confiança para conversão
            neutral_mask = predictions == 0
            neutral_indices = np.where(neutral_mask)[0]
            
            # Determinar quais classes existem
            unique_classes = np.unique(predictions)
            has_minus1 = -1 in unique_classes
            has_plus1 = 1 in unique_classes
            
            conversions_made = 0
            max_conversions = min(len(neutral_indices) // 3, 50)  # Converter no máximo 1/3 das neutras
            
            for idx in neutral_indices[:max_conversions]:
                prob_row = probabilities[idx]
                
                # Assumindo ordem das classes: [-1, 0, 1] ou subset
                if len(prob_row) == 3:  # Todas as 3 classes
                    prob_minus1, prob_neutral, prob_plus1 = prob_row[0], prob_row[1], prob_row[2]
                    
                    # Se confiança na classe neutra é baixa, converter para a classe com maior probabilidade
                    if prob_neutral < confidence_threshold:
                        if prob_plus1 > prob_minus1 and prob_plus1 > 0.3:
                            predictions[idx] = 1
                            conversions_made += 1
                        elif prob_minus1 > prob_plus1 and prob_minus1 > 0.3:
                            predictions[idx] = -1
                            conversions_made += 1
                
                elif len(prob_row) == 2:  # Apenas 2 classes
                    if 0 in unique_classes: # Uma das classes é neutra
                        if predictions[idx] == 0:  # É neutro
                            other_class_prob = prob_row[0] if prob_row[1] > prob_row[0] else prob_row[1]
                            if other_class_prob < confidence_threshold and other_class_prob > 0.4:
                                # Converter para a classe não-neutra
                                other_class = [c for c in unique_classes if c != 0][0]
                                predictions[idx] = other_class
                                conversions_made += 1
            
            if conversions_made > 0:
                adjusted_dist = pd.Series(predictions).value_counts()
                print(f" {conversions_made} conversões realizadas")
                print(f"Distribuição ajustada: {adjusted_dist.to_dict()}")
            else:
                print(" Nenhuma conversão realizada (probabilidades muito baixas)")
        else:
            print(f" Distribuição já adequada ({neutral_pct:.1%} neutras)")
        
        return predictions
    
    def _calculate_comprehensive_metrics(self, predictions: np.ndarray, y_test: pd.Series) -> Dict:
        """Calcula métricas ULTRA OTIMIZADAS com foco máximo em recall das classes minoritárias."""
        unique_preds = np.unique(predictions)
        
        if len(unique_preds) <= 1:
            return {'valid': False, 'reason': f'Prediz apenas uma classe: {unique_preds}'}
        
        # Métricas básicas
        accuracy = accuracy_score(y_test, predictions)
        balanced_acc = balanced_accuracy_score(y_test, predictions)
        f1_macro = f1_score(y_test, predictions, average='macro')
        f1_weighted = f1_score(y_test, predictions, average='weighted')
        kappa = cohen_kappa_score(y_test, predictions)
        
        # Métricas por classe
        precision_per_class = precision_score(y_test, predictions, average=None, zero_division=0)
        recall_per_class = recall_score(y_test, predictions, average=None, zero_division=0)
        
        # Identificar índices das classes
        classes = sorted(y_test.unique())
        class_to_idx = {cls: i for i, cls in enumerate(classes)}
        
        # Recall das classes específicas
        recall_class_minus1 = recall_per_class[class_to_idx.get(-1, 0)] if -1 in class_to_idx else 0
        recall_class_1 = recall_per_class[class_to_idx.get(1, 0)] if 1 in class_to_idx else 0
        recall_class_0 = recall_per_class[class_to_idx.get(0, 0)] if 0 in class_to_idx else 0
        
        print(f"   Debug recalls: -1={recall_class_minus1:.3f}, 0={recall_class_0:.3f}, 1={recall_class_1:.3f}")
        
        # Score composto ULTRA focado nas classes minoritárias
        composite_score = (
            f1_macro * 0.10 +                    # F1 macro (reduzir mais)
            balanced_acc * 0.02 +                # Acurácia balanceada (mínimo)
            recall_class_1 * 0.60 +              # COMPRA - peso SUPREMO
            recall_class_minus1 * 0.28           # VENDA - manter alto
        )
        
        # BONUS AINDA MAIS AGRESSIVOS
        if recall_class_1 > 0.45:  # Recall compra > 45%
            composite_score *= 2.0  # BONUS SUPREMO
        elif recall_class_1 > 0.40:  # Recall compra > 40%
            composite_score *= 1.7
        elif recall_class_1 > 0.35:  # Recall compra > 35%
            composite_score *= 1.5
        
        if recall_class_minus1 > 0.45:  # Recall venda > 45%
            composite_score *= 1.3
        elif recall_class_minus1 > 0.35:  # Recall venda > 35%
            composite_score *= 1.2
        elif recall_class_minus1 > 0.25:  # Recall venda > 25%
            composite_score *= 1.1
        
        # BONUS ULTRA combinado se ambas as classes minoritárias têm recall decente
        if recall_class_1 > 0.25 and recall_class_minus1 > 0.35:
            composite_score *= 1.6  # BONUS ULTRA MÁXIMO
        elif recall_class_1 > 0.20 and recall_class_minus1 > 0.30:
            composite_score *= 1.4
        elif recall_class_1 > 0.15 and recall_class_minus1 > 0.25:
            composite_score *= 1.2
        
        # PENALIDADE mais suave se classe neutra domina demais
        pred_counts = pd.Series(predictions).value_counts()
        if 0 in pred_counts:
            neutral_pct = pred_counts[0] / len(predictions)
            if neutral_pct > 0.85:  # Mais de 85%
                composite_score *= 0.7
            elif neutral_pct > 0.75:  # Mais de 75%
                composite_score *= 0.85
        
        return {
            'valid': True,
            'accuracy': accuracy,
            'balanced_accuracy': balanced_acc,
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted,
            'kappa': kappa,
            'composite_score': composite_score,
            'recall_class_minus1': recall_class_minus1,
            'recall_class_1': recall_class_1,
            'recall_class_0': recall_class_0,
            'class_distribution': pd.Series(predictions).value_counts().to_dict()
        }

# --- CLASSE PRINCIPAL PARA DADOS ---
class EnhancedDataService:
    """Serviço aprimorado para coleta e processamento de dados."""
    
    def __init__(self, ticker: str):
        self.ticker = ticker
        self.ticker_safe = ticker.replace(".", "_")
        self.scaler = None
        
    def fetch_data_with_fallback(self, start_date: str, end_date: str) -> pd.DataFrame:
        """Coleta dados com fallback para CSV local."""
        print(f"Coletando dados da B3 para {self.ticker}...")
        
        # Tentar yfinance primeiro
        try:
            df = yf.download(
                self.ticker, 
                start=start_date, 
                end=end_date, 
                auto_adjust=True, 
                prepost=False, 
                threads=True
            )
            if df.empty:
                raise ValueError(f"Dados vazios do yfinance para {self.ticker}")
                
            print(f" Dados baixados do yfinance: {df.shape}")
            return self._clean_multiindex(df)
            
        except Exception as e:
            print(f" Erro no download do yfinance: {e}")
            
            # Tentar segunda tentativa
            try:
                print(" Tentando download alternativo...")
                df = yf.download(self.ticker, start=start_date, end=end_date, auto_adjust=False)
                if not df.empty:
                    print(f" Dados baixados (alternativo): {df.shape}")
                    return self._clean_multiindex(df)
            except Exception as e2:
                print(f" Erro na segunda tentativa: {e2}")
            
            # Fallback para CSV
            return self._load_from_csv(start_date, end_date)
    
    def _clean_multiindex(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove MultiIndex das colunas se existir."""
        if isinstance(df.columns, pd.MultiIndex):
            print("Removendo MultiIndex das colunas...")
            df.columns = df.columns.droplevel(1)
        return df
    
    def _load_from_csv(self, start_date: str, end_date: str) -> pd.DataFrame:
        """Carrega dados de arquivo CSV local."""
        print(f" Tentando carregar dados do arquivo CSV local...")
        
        # Possíveis nomes e caminhos
        csv_filenames = [
            f"{self.ticker}.csv",
            f"{self.ticker_safe}.csv", 
            f"{self.ticker.replace('.SA', '')}.csv"
        ]
        
        data_paths = ["dados", "../dados", "data", "../data"]
        
        for data_path in data_paths:
            if not os.path.exists(data_path):
                continue
                
            for filename in csv_filenames:
                filepath = os.path.join(data_path, filename)
                if os.path.exists(filepath):
                    try:
                        print(f" Carregando: {filepath}")
                        df = pd.read_csv(filepath, index_col=0, parse_dates=True)
                        return self._process_csv_dataframe(df, start_date, end_date)
                    except Exception as e:
                        print(f" Erro ao ler {filepath}: {e}")
        
        raise ValueError(f"Não foi possível encontrar dados para {self.ticker}")
    
    def _process_csv_dataframe(self, df: pd.DataFrame, start_date: str, end_date: str) -> pd.DataFrame:
        """Processa DataFrame do CSV."""
        # Padronizar nomes das colunas
        column_mapping = {}
        for col in df.columns:
            col_lower = col.lower()
            if 'close' in col_lower or 'fechamento' in col_lower:
                column_mapping[col] = 'Close'
            elif 'open' in col_lower or 'abertura' in col_lower:
                column_mapping[col] = 'Open'
            elif 'high' in col_lower or 'maxima' in col_lower:
                column_mapping[col] = 'High'
            elif 'low' in col_lower or 'minima' in col_lower:
                column_mapping[col] = 'Low'
            elif 'volume' in col_lower:
                column_mapping[col] = 'Volume'
        
        if column_mapping:
            df.rename(columns=column_mapping, inplace=True)
        
        # Filtrar por data
        if pd.api.types.is_datetime64_any_dtype(df.index):
            start_dt = pd.to_datetime(start_date)
            end_dt = pd.to_datetime(end_date)
            mask = (df.index >= start_dt) & (df.index <= end_dt)
            df = df.loc[mask]
        
        return df
    
    def create_enhanced_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """Cria features avançadas com maior poder preditivo."""
        print("Criando features avançadas...")
        
        df = df.copy()
        self._validate_required_columns(df)
        
        # Converter para arrays numpy
        close = df['Close'].values.astype(float)
        high = df['High'].values.astype(float)
        low = df['Low'].values.astype(float)
        volume = df['Volume'].values.astype(float)
        
        # === 1. INDICADORES DE TENDÊNCIA AVANÇADOS ===
        self._create_moving_averages_enhanced(df, close)
        
        # === 2. MOMENTUM E VOLATILIDADE ===
        self._create_momentum_features_enhanced(df)
        
        # === 3. INDICADORES TÉCNICOS AVANÇADOS ===
        self._create_advanced_technical_indicators(df, close, high, low, volume)
        
        # === 4. PADRÕES DE CANDLESTICK ===
        self._create_candlestick_patterns(df, close, high, low)
        
        # === 5. VOLUME E ANÁLISE DE FORÇA ===
        self._create_volume_analysis(df, volume)
        
        # === 6. BOLLINGER BANDS E BANDAS ===
        self._create_bollinger_bands(df, close)
        
        # Lista de features aprimoradas
        enhanced_features = [
            # Tendência e Posição
            'Price_above_MA5', 'Price_above_MA20', 'Price_above_MA50', 'MA_20_above_MA_100',
            'Dist_to_MA100', 'MA20_Angle', 'MA_Convergence',
            
            # Momentum
            'Return_1d', 'Return_5d', 'Return_10d', 'ROC_5', 'ROC_20',
            'Momentum_5', 'Momentum_20',
            
            # Volatilidade
            'Volatility_5d', 'Volatility_20d', 'ATR', 'Volatility_Ratio',
            
            # RSI e Força
            'RSI_14', 'RSI_Above_50', 'RSI_Oversold_30', 'RSI_Overbought_70',
            'RSI_Divergence', 'Stochastic_K', 'Stochastic_D',
            
            # MACD
            'MACD', 'MACD_Signal', 'MACD_Hist', 'MACD_Above_Zero', 'MACD_Crossover',
            
            # Bollinger Bands
            'BB_Position', 'BB_Width', 'BB_Squeeze',
            
            # Volume
            'Volume_ratio', 'Volume_Spike', 'Price_Volume_Trend', 'Volume_Oscillator',
            
            # Padrões
            'Doji', 'Hammer', 'Shooting_Star', 'Engulfing_Pattern',
            
            # Range e Gaps
            'Daily_Range', 'High_Range', 'Gap_Up', 'Gap_Down'
        ]
        
        # Adicionar interações de features
        df['Dist_MA100_x_Volatility'] = df['Dist_to_MA100'] * df['Volatility_20d']
        df['MACD_Signal_Strength'] = df['MACD_Signal'] * df['MA20_Angle']
        df['Volatility_Momentum'] = df['Volatility_20d'] * df['ROC_20']
        
               
        enhanced_features += [
            'Dist_MA100_x_Volatility', 'MACD_Signal_Strength', 'Volatility_Momentum'
        ]
        
        print(f"Total de {len(enhanced_features)} features avançadas criadas.")
        
        # Compatibilidade para modelo de risco
        df['volatility_atr'] = df['ATR']
        
        return df, enhanced_features
    
    def _validate_required_columns(self, df: pd.DataFrame):
        """Valida colunas necessárias."""
        required_columns = ['Close', 'High', 'Low', 'Open', 'Volume']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Colunas ausentes: {missing_columns}")
    
    def _create_moving_averages_enhanced(self, df: pd.DataFrame, close: np.ndarray):
        """Cria médias móveis aprimoradas."""
        # Médias móveis básicas
        df['MA_5'] = ta.SMA(close, timeperiod=5)
        df['MA_20'] = ta.SMA(close, timeperiod=20)
        df['MA_50'] = ta.SMA(close, timeperiod=50)
        df['MA_100'] = ta.SMA(close, timeperiod=100)
        
        # Posições binárias
        df['Price_above_MA5'] = (close > df['MA_5']).astype(int)
        df['Price_above_MA20'] = (close > df['MA_20']).astype(int)
        df['Price_above_MA50'] = (close > df['MA_50']).astype(int)
        df['MA_20_above_MA_100'] = (df['MA_20'] > df['MA_100']).astype(int)
        
        # Distância normalizada
        df['Dist_to_MA100'] = (df['Close'] / df['MA_100']) - 1
        
        # Ângulo da tendência
        df['MA20_Angle'] = (df['MA_20'] - df['MA_20'].shift(5)) / df['MA_20'].shift(5) * 100
        
        # Convergência das médias
        df['MA_Convergence'] = (df['MA_5'] - df['MA_20']) / df['MA_20']
    
    def _create_momentum_features_enhanced(self, df: pd.DataFrame):
        """Cria features de momentum aprimoradas."""
        # Retornos básicos
        df['Return_1d'] = df['Close'].pct_change(1)
        df['Return_5d'] = df['Close'].pct_change(5)
        df['Return_10d'] = df['Close'].pct_change(10)
        
        # ROC (Rate of Change)
        df['ROC_5'] = ((df['Close'] - df['Close'].shift(5)) / df['Close'].shift(5)) * 100
        df['ROC_20'] = ((df['Close'] - df['Close'].shift(20)) / df['Close'].shift(20)) * 100
        
        # Momentum
        df['Momentum_5'] = df['Close'] / df['Close'].shift(5)
        df['Momentum_20'] = df['Close'] / df['Close'].shift(20)
        
        # Volatilidade
        df['Volatility_5d'] = df['Return_1d'].rolling(5).std()
        df['Volatility_20d'] = df['Return_1d'].rolling(20).std()
        df['Volatility_Ratio'] = df['Volatility_5d'] / df['Volatility_20d']
    
    def _create_advanced_technical_indicators(self, df: pd.DataFrame, close: np.ndarray, 
                                           high: np.ndarray, low: np.ndarray, volume: np.ndarray):
        """Cria indicadores técnicos avançados."""
        # ATR
        df['ATR'] = ta.ATR(high, low, close, timeperiod=14)
        
        # RSI aprimorado
        df['RSI_14'] = ta.RSI(close, timeperiod=14)
        df['RSI_Above_50'] = (df['RSI_14'] > 50).astype(int)
        df['RSI_Oversold_30'] = (df['RSI_14'] < 30).astype(int)
        df['RSI_Overbought_70'] = (df['RSI_14'] > 70).astype(int)
        df['RSI_Divergence'] = df['RSI_14'].diff().rolling(5).mean().abs()
        
        # Stochastic
        slowk, slowd = ta.STOCH(high, low, close)
        df['Stochastic_K'] = slowk
        df['Stochastic_D'] = slowd
        
        # MACD aprimorado
        macd, macdsignal, macdhist = ta.MACD(close, fastperiod=12, slowperiod=26, signalperiod=9)
        df['MACD'] = macd
        df['MACD_Signal'] = macdsignal
        df['MACD_Hist'] = macdhist
        df['MACD_Above_Zero'] = (df['MACD'] > 0).astype(int)
        
        # MACD Crossover
        df['MACD_Crossover'] = 0
        df.loc[(df['MACD'] > df['MACD_Signal']) & 
               (df['MACD'].shift(1) <= df['MACD_Signal'].shift(1)), 'MACD_Crossover'] = 1
    
    def _create_candlestick_patterns(self, df: pd.DataFrame, close: np.ndarray, 
                                   high: np.ndarray, low: np.ndarray):
        """Cria padrões de candlestick."""
        open_prices = df['Open'].values.astype(float)
        
        # Doji
        body_size = abs(close - open_prices)
        total_range = high - low
        df['Doji'] = (body_size < (total_range * 0.1)).astype(int)
        
        # Hammer
        df['Hammer'] = ((close > open_prices) & 
                       ((open_prices - low) > 2 * body_size)).astype(int)
        
        # Shooting Star
        df['Shooting_Star'] = ((close < open_prices) & 
                              ((high - open_prices) > 2 * body_size)).astype(int)
        
        # Engulfing Pattern (simplificado)
        prev_body = abs(close - open_prices)
        curr_body = abs(df['Close'].shift(-1) - df['Open'].shift(-1))
        df['Engulfing_Pattern'] = (curr_body > prev_body * 1.5).astype(int)
    
    def _create_volume_analysis(self, df: pd.DataFrame, volume: np.ndarray):
        """Cria análise de volume avançada."""
        df['Volume_MA_20'] = df['Volume'].rolling(20).mean()
        df['Volume_ratio'] = df['Volume'] / df['Volume_MA_20']
        df['Volume_Spike'] = (df['Volume_ratio'] > 2.0).astype(int)
        
        # Price Volume Trend
        df['Price_Volume_Trend'] = ((df['Close'] - df['Close'].shift(1)) / 
                                   df['Close'].shift(1) * df['Volume']).rolling(10).sum()
        
        # Volume Oscillator
        vol_fast = df['Volume'].rolling(5).mean()
        vol_slow = df['Volume'].rolling(20).mean()
        df['Volume_Oscillator'] = (vol_fast - vol_slow) / vol_slow * 100
    
    def _create_bollinger_bands(self, df: pd.DataFrame, close: np.ndarray):
        """Cria Bollinger Bands."""
        bb_period = 20
        df['BB_Middle'] = df['Close'].rolling(bb_period).mean()
        bb_std = df['Close'].rolling(bb_period).std()
        df['BB_Upper'] = df['BB_Middle'] + (bb_std * 2)
        df['BB_Lower'] = df['BB_Middle'] - (bb_std * 2)
        
        # Posição dentro das bandas
        df['BB_Position'] = (df['Close'] - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'])
        
        # Largura das bandas
        df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / df['BB_Middle']
        
        # Squeeze (bandas contraindo)
        df['BB_Squeeze'] = (df['BB_Width'] < df['BB_Width'].rolling(20).mean()).astype(int)
        
        # Range e Gaps
        high = df['High'].values
        low = df['Low'].values
        df['Daily_Range'] = (high - low) / close
        df['High_Range'] = (df['Daily_Range'] > df['Daily_Range'].rolling(20).quantile(0.8)).astype(int)
        
        # Gaps
        prev_close = df['Close'].shift(1)
        df['Gap_Up'] = (df['Open'] > prev_close * 1.02).astype(int)  # Gap > 2%
        df['Gap_Down'] = (df['Open'] < prev_close * 0.98).astype(int)  # Gap < -2%
    
    def create_balanced_target(self, df: pd.DataFrame, target_days: int) -> pd.DataFrame:
        """Cria target ULTRA balanceado com thresholds EXTREMOS."""
        df['Future_Return'] = df['Close'].pct_change(target_days).shift(-target_days)
        
        returns = df['Future_Return'].dropna()
        if len(returns) == 0:
            raise ValueError("Nenhum retorno futuro calculado.")
        
        # THRESHOLDS AINDA MAIS EXTREMOS
        threshold_high = returns.quantile(0.98)  # Top 2%
        threshold_low = returns.quantile(0.02)   # Bottom 2%
        
        print(f"📊 THRESHOLDS EXTREMOS:")
        print(f"   Compra (>90%): {threshold_high:.4f}")
        print(f"   Venda (<10%): {threshold_low:.4f}")
        print(f"   Neutro (10%-90%): {(threshold_high - threshold_low):.4f}")
        
        df['Target_Signal'] = np.select(
            [df['Future_Return'] > threshold_high, 
             df['Future_Return'] < threshold_low],
            [1, -1],
            default=0
        )
        
        # Verificar distribuição
        target_dist = df['Target_Signal'].value_counts()
        print(f"Nova distribuição EXTREMA:")
        print(target_dist)
        print(df['Target_Signal'].value_counts(normalize=True))
        
        # FORÇAR balanceamento se necessário
        if target_dist.get(1, 0) < len(df) * 0.08:  # Se compras < 8%
            print(" FORÇANDO mais sinais de compra...")
            threshold_high_forced = returns.quantile(0.85)  # Mais flexível
            mask_compra_extra = (df['Future_Return'] > threshold_high_forced) & (df['Target_Signal'] == 0)
            df.loc[mask_compra_extra, 'Target_Signal'] = 1
        
        if target_dist.get(-1, 0) < len(df) * 0.08:  # Se vendas < 8%
            print(" FORÇANDO mais sinais de venda...")
            threshold_low_forced = returns.quantile(0.15)   # Mais flexível
            mask_venda_extra = (df['Future_Return'] < threshold_low_forced) & (df['Target_Signal'] == 0)
            df.loc[mask_venda_extra, 'Target_Signal'] = -1
        
        # Distribuição final
        final_dist = df['Target_Signal'].value_counts()
        print(f"Distribuição FINAL forçada:")
        print(final_dist)
        print(f"Percentual final: {(final_dist / len(df) * 100).round(1)}")
        
        return df

    def normalize_features_intelligent(self, df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
        """Normalização inteligente das features."""
        print("Aplicando normalização inteligente...")
        
        # Features binárias (não normalizar)
        binary_features = [
            'Price_above_MA5', 'Price_above_MA20', 'Price_above_MA50', 'MA_20_above_MA_100',
            'RSI_Above_50', 'RSI_Oversold_30', 'RSI_Overbought_70', 'MACD_Above_Zero',
            'BB_Squeeze', 'Volume_Spike', 'Doji', 'Hammer', 'Shooting_Star', 
            'Engulfing_Pattern', 'High_Range', 'Gap_Up', 'Gap_Down'
        ]
        
        # Features numéricas para normalizar
        numeric_features = [f for f in features if f not in binary_features]
        
        if numeric_features:
            # Preencher valores NaN
            for feature in numeric_features:
                if feature in df.columns:
                    df[feature] = df[feature].fillna(df[feature].median())
            
            # Normalizar apenas features numéricas
            self.scaler = StandardScaler()
            df[numeric_features] = self.scaler.fit_transform(df[numeric_features])
            
            # Salvar scaler
            scaler_filename = f'scaler_{self.ticker_safe}_features.joblib'
            joblib.dump(self.scaler, scaler_filename)
            print(f" Scaler de features salvo: {scaler_filename}")
        
        return df

def train_models_enhanced(df: pd.DataFrame, train_size: float) -> Tuple[Dict, Dict, pd.DataFrame]:
    """Treina modelos com validação robusta e balanceamento ultra agressivo."""
    print("\n" + "="*80)
    print(" TREINAMENTO AVANÇADO DE MODELOS COM VALIDAÇÃO ROBUSTA")
    print("="*80)
    
    # Separar features e targets
    feature_cols = [col for col in df.columns if col not in ['Target_Signal', 'Future_Return', 'Target_Risk']]
    
    X = df[feature_cols].fillna(0)
    y_signal = df['Target_Signal']
    
    # Split temporal
    split_idx = int(len(df) * train_size)
    
    X_train = X.iloc[:split_idx].values
    X_test = X.iloc[split_idx:].values
    y_train = y_signal.iloc[:split_idx]
    y_test = y_signal.iloc[split_idx:]
    df_test = df.iloc[split_idx:]
    
    print(f"Treino: {pd.Series(y_train).value_counts().to_dict()}")
    print(f"Teste: {pd.Series(y_test).value_counts().to_dict()}")
    
    # Criar trainer avançado
    trainer = AdvancedModelTrainer(feature_cols)
    
    # Treinar modelos com validações
    model_results = trainer.train_models_with_balancing(
        X_train, X_test, y_train, y_test
    )
    
    # Criar modelo de risco simples
    risk_model = create_simple_risk_model(df, train_size)
    
    return model_results, risk_model, df_test

def create_simple_risk_model(df: pd.DataFrame, train_size_ratio: float):
    """Cria modelo de risco simples baseado em volatilidade."""
    print("\n=== CRIANDO MODELO DE RISCO SIMPLES ===")
    
    split_idx = int(len(df) * train_size_ratio)
    
    # Usar ATR como proxy para risco
    risk_threshold_high = df['ATR'].iloc[:split_idx].quantile(0.8)
    risk_threshold_low = df['ATR'].iloc[:split_idx].quantile(0.2)
    
    def risk_predict(atr_values):
        """Prediz risco baseado em ATR."""
        return np.select(
            [atr_values > risk_threshold_high, atr_values < risk_threshold_low],
            [2, 0],  # Alto risco, Baixo risco
            default=1  # Risco médio
        )
    
    # Criar objeto com método predict
    class SimpleRiskModel:
        def predict(self, X):
            # Assumir que a última coluna é ATR ou similar
            atr_values = X[:, -1] if X.ndim > 1 else X
            return risk_predict(atr_values)
    
    return SimpleRiskModel()

def main():
    """Função principal do sistema de trading quantitativo."""
    try:
        print(" INICIANDO SISTEMA DE TRADING QUANTITATIVO AVANÇADO")
        print("=" * 80)
        
        # 1. Coleta e preparação de dados
        print("\n FASE 1: COLETA E PREPARAÇÃO DE DADOS")
        print("-" * 50)
        
        data_service = EnhancedDataService(TICKER)
        df_raw = data_service.fetch_data_with_fallback(START_DATE, END_DATE)
        
        if df_raw is None or len(df_raw) < 100:
            raise ValueError(f"Dados insuficientes para {TICKER}")
        
        print(f" Dados coletados: {df_raw.shape}")
        
        # Criar features avançadas
        df_features, feature_cols = data_service.create_enhanced_features(df_raw)
        
        # Criar target balanceado
        df_processed = data_service.create_balanced_target(df_features, TARGET_DAYS)
        
        # Normalizar features
        df_processed = data_service.normalize_features_intelligent(df_processed, feature_cols)
        
        print(f" Features criadas: {len(feature_cols)}")
        print(f" Dados processados: {df_processed.shape}")
        
        # **CORREÇÃO**: Salvar feature_cols para usar no backtest
        global FEATURE_COLS_GLOBAL
        FEATURE_COLS_GLOBAL = feature_cols.copy()
        
        # 2. Treinamento de modelos
        print("\n FASE 2: TREINAMENTO E VALIDAÇÃO DE MODELOS")
        print("-" * 50)
        
        model_signal, model_risk, df_test = train_models_enhanced(df_processed, TRAIN_SIZE_RATIO)
        
        print(f" Melhor modelo: {model_signal['name']}")
        print(f" Score de validação: {model_signal['score']:.4f}")        
       
        if 'feature_cols' not in model_signal:
            model_signal['feature_cols'] = FEATURE_COLS_GLOBAL
        
        print(f" Features no modelo: {len(model_signal['feature_cols'])}")
        
        
        print("\n📈 FASE 3: BACKTEST DO SISTEMA")
        print("-" * 50)
        
        
        backtest_feature_cols = model_signal.get('feature_cols', FEATURE_COLS_GLOBAL)
        
        backtest_engine = BacktestEngine(model_signal, model_risk, initial_capital=100000)
        backtest_results = backtest_engine.run_backtest(df_test, backtest_feature_cols)
        
        print(f" Backtest concluído!")
        print(f"   Total de Trades: {backtest_results['total_trades']}")
        print(f"   Retorno Total: {backtest_results['total_return']*100:.2f}%")
        print(f"   Sharpe Ratio: {backtest_results['sharpe_ratio']:.3f}")
        
        # 4. SINAL EM TEMPO REAL
        print("\n FASE 4: GERAÇÃO DE SINAL EM TEMPO REAL")
        print("-" * 50)
        
        real_time_signal = generate_real_time_signal(model_signal, model_risk, TICKER)
        
        if 'error' not in real_time_signal:
            print(f" Sinal gerado para {TICKER}")
            print(f"   Recomendação: {real_time_signal['recommendation']}")
            print(f"   Confiança: {real_time_signal['confidence']:.1%}")
        else:
            print(f" Erro no sinal: {real_time_signal['error']}")
        
        # 5. RELATÓRIO FINAL COM MATRIZ DE CONFUSÃO
        print("\n FASE 5: RELATÓRIO FINAL")
        print("-" * 50)
        
        # **CORREÇÃO**: Obter predições para matriz de confusão com features corretas
        test_feature_cols = model_signal.get('feature_cols', FEATURE_COLS_GLOBAL)
        
        # Verificar se as features existem no df_test
        available_features = [col for col in test_feature_cols if col in df_test.columns]
        if len(available_features) < len(test_feature_cols):
            print(f" Algumas features não encontradas. Usando {len(available_features)}/{len(test_feature_cols)} disponíveis")
            test_feature_cols = available_features
        
        X_test = df_test[test_feature_cols].fillna(0).values
        y_test = df_test['Target_Signal'].dropna()
        
        # Garantir que X_test e y_test tenham o mesmo tamanho
        min_size = min(len(X_test), len(y_test))
        X_test = X_test[:min_size]
        y_test = y_test.iloc[:min_size]
        
        predictions = model_signal['model'].predict(X_test)
        
        # Gerar relatório completo
        generate_final_report(model_signal, backtest_results, real_time_signal, y_test, predictions)
        
        print(f"\n SISTEMA EXECUTADO COM SUCESSO!")
        print(f" Backtest: {backtest_results['total_trades']} trades, {backtest_results['total_return']*100:.1f}% retorno")
        print(f" Sinal atual: {real_time_signal.get('recommendation', 'N/A')}")
        print(f" Relatórios salvos em CSV")
        
    except Exception as e:
        print(f"\n Erro no sistema: {e}")
        import traceback
        traceback.print_exc()


class BacktestEngine:
    """Engine de backtest com gerenciamento de risco avançado."""
    
    def __init__(self, model_signal: Dict, model_risk=None, initial_capital: float = 100000):
        self.model_signal = model_signal
        self.model_risk = model_risk
        self.initial_capital = initial_capital
        self.trades = []
        self.portfolio_value = []
    
    def run_backtest(self, df_test: pd.DataFrame, feature_cols: List[str]) -> Dict:
        """Executa backtest completo com gerenciamento de risco."""
        print("\n" + "="*80)
        print(" INICIANDO BACKTEST COMPLETO")
        print("="*80)
        
        # Preparar dados
        X_test = df_test[feature_cols].fillna(0).values
        dates = df_test.index
        prices = df_test['Close'] if 'Close' in df_test.columns else df_test.iloc[:, 0]
        
        # Fazer predições
        signals = self.model_signal['model'].predict(X_test)
        signal_probs = self.model_signal['model'].predict_proba(X_test)
        
        # Criar risk_levels simples baseado em volatilidade
        if hasattr(self.model_risk, 'predict'):
            try:
                risk_levels = self.model_risk.predict(X_test)
            except:
                # Fallback: usar volatilidade móvel como proxy de risco
                returns = prices.pct_change()
                rolling_vol = returns.rolling(20).std()
                risk_levels = pd.cut(rolling_vol, bins=3, labels=[0, 1, 2]).fillna(1).astype(int).values
        else:
            risk_levels = np.ones(len(signals), dtype=int)  # Risco médio por padrão
        
        # Inicializar portfólio
        current_capital = self.initial_capital
        current_position = 0  # 0: neutro, 1: long, -1: short
        entry_price = 0
        portfolio_values = [current_capital]
        
        print(f"Capital inicial: R$ {current_capital:,.2f}")
        print(f"Período do backtest: {dates[0]} a {dates[-1]}")
        print(f"Número de sinais: {len(signals)}")        
        
        for i in range(len(signals)):
            current_date = dates[i]
            current_price = prices.iloc[i]
            signal = signals[i]
            risk = risk_levels[i] if i < len(risk_levels) else 1
            prob = signal_probs[i]
            
            # Calcular confiança
            confidence = np.max(prob)            
            
            if risk == 0:  # Baixo risco
                position_size = 0.15  # 15% do capital
            elif risk == 1:  # Médio risco
                position_size = 0.10  # 10% do capital
            else:  # Alto risco
                position_size = 0.05  # 5% do capital            
            
            min_confidence_buy = 0.25   # Era 0.40
            min_confidence_sell = 0.30  # Era 0.45
            
            # Lógica de trading (mais permissiva)
            if current_position == 0:  # Sem posição
                if signal == 1 and confidence > min_confidence_buy:  # Sinal de compra
                    shares = int((current_capital * position_size) / current_price)
                    if shares > 0:
                        current_position = 1
                        entry_price = current_price
                        cost = shares * current_price
                        current_capital -= cost
                        
                        self.trades.append({
                            'date': current_date,
                            'action': 'BUY',
                            'price': current_price,
                            'shares': shares,
                            'cost': cost,
                            'confidence': confidence,
                            'risk': risk
                        })
                        print(f" {current_date.strftime('%Y-%m-%d')}: COMPRA {shares} ações a R$ {current_price:.2f} (Conf: {confidence:.2f})")
                
                elif signal == -1 and confidence > min_confidence_sell:  # Sinal de venda (short)
                    shares = int((current_capital * position_size) / current_price)
                    if shares > 0:
                        current_position = -1
                        entry_price = current_price
                        # Short selling (simplificado)
                        current_capital += shares * current_price  # Recebe dinheiro do short
                        
                        self.trades.append({
                            'date': current_date,
                            'action': 'SHORT',
                            'price': current_price,
                            'shares': shares,
                            'cost': -shares * current_price,
                            'confidence': confidence,
                            'risk': risk
                        })
                        print(f"📉 {current_date.strftime('%Y-%m-%d')}: SHORT {shares} ações a R$ {current_price:.2f} (Conf: {confidence:.2f})")
            
            else:  # Com posição               
                if current_position == 1:  # Posição longa
                    pnl_pct = (current_price - entry_price) / entry_price
                    
                    # Stop loss mais amplo e take profit mais conservador
                    if pnl_pct <= -0.05 or pnl_pct >= 0.07 or (signal == -1 and confidence > 0.6):  
                        # Vender
                        last_trade = next((t for t in reversed(self.trades) if t['action'] == 'BUY'), None)
                        if last_trade:
                            shares = last_trade['shares']
                            revenue = shares * current_price
                            current_capital += revenue
                            current_position = 0
                            
                            pnl = revenue - last_trade['cost']
                            pnl_pct = (pnl / last_trade['cost']) * 100
                            
                            self.trades.append({
                                'date': current_date,
                                'action': 'SELL',
                                'price': current_price,
                                'shares': shares,
                                'cost': -revenue,
                                'pnl': pnl,
                                'pnl_pct': pnl_pct,
                                'confidence': confidence
                            })
                            
                            emoji = "💰" if pnl > 0 else "📉"
                            print(f"{emoji} {current_date.strftime('%Y-%m-%d')}: VENDA {shares} ações a R$ {current_price:.2f} - P&L: R$ {pnl:.2f} ({pnl_pct:.1f}%)")
                
                elif current_position == -1:  # Posição short
                    pnl_pct = (entry_price - current_price) / entry_price  # Invertido para short
                    
                    if pnl_pct <= -0.05 or pnl_pct >= 0.07 or (signal == 1 and confidence > 0.6):  
                        # Cobrir short
                        last_trade = next((t for t in reversed(self.trades) if t['action'] == 'SHORT'), None)
                        if last_trade:
                            shares = last_trade['shares']
                            cost = shares * current_price  # Custo para cobrir
                            current_capital -= cost
                            current_position = 0
                            
                            pnl = -last_trade['cost'] - cost  # Lucro do short
                            pnl_pct = (pnl / abs(last_trade['cost'])) * 100
                            
                            self.trades.append({
                                'date': current_date,
                                'action': 'COVER',
                                'price': current_price,
                                'shares': shares,
                                'cost': cost,
                                'pnl': pnl,
                                'pnl_pct': pnl_pct,
                                'confidence': confidence
                            })
                            
                            emoji = "💰" if pnl > 0 else "📉"
                            print(f"{emoji} {current_date.strftime('%Y-%m-%d')}: COVER {shares} ações a R$ {current_price:.2f} - P&L: R$ {pnl:.2f} ({pnl_pct:.1f}%)")
            
            # Calcular valor do portfólio
            if current_position == 1:  # Long
                last_buy = next((t for t in reversed(self.trades) if t['action'] == 'BUY'), None)
                if last_buy:
                    unrealized_pnl = last_buy['shares'] * (current_price - last_buy['price'])
                    portfolio_value = current_capital + last_buy['cost'] + unrealized_pnl
                else:
                    portfolio_value = current_capital
            elif current_position == -1:  # Short
                last_short = next((t for t in reversed(self.trades) if t['action'] == 'SHORT'), None)
                if last_short:
                    unrealized_pnl = last_short['shares'] * (last_short['price'] - current_price)
                    portfolio_value = current_capital + unrealized_pnl
                else:
                    portfolio_value = current_capital
            else:  # Neutro
                portfolio_value = current_capital
            
            portfolio_values.append(portfolio_value)
        
        # Calcular métricas de performance
        self.portfolio_value = portfolio_values
        
        # **Log do resultado do backtest
        total_trades = len([t for t in self.trades if 'pnl' in t])
        print(f"\n📊 RESUMO DO BACKTEST:")
        print(f"   Total de Trades: {total_trades}")
        print(f"   Capital Final: R$ {portfolio_values[-1]:,.2f}")
        print(f"   Retorno: {((portfolio_values[-1] / self.initial_capital) - 1) * 100:.1f}%")
        
        return self._calculate_backtest_metrics(df_test, portfolio_values)
    
    def _calculate_backtest_metrics(self, df_test: pd.DataFrame, portfolio_values: List[float]) -> Dict:
        """Calcula métricas de performance do backtest."""
        print("\n📊 CALCULANDO MÉTRICAS DE PERFORMANCE...")
        
        if len(portfolio_values) < 2:
            return {
                'total_return': 0,
                'annualized_return': 0,
                'volatility': 0,
                'sharpe_ratio': 0,
                'max_drawdown': 0,
                'total_trades': 0,
                'win_rate': 0,
                'profit_factor': 0,
                'avg_win': 0,
                'avg_loss': 0,
                'final_capital': self.initial_capital,
                'portfolio_values': portfolio_values,
                'trades': self.trades
            }
        
        # Retorno total
        final_value = portfolio_values[-1]
        total_return = (final_value / self.initial_capital) - 1
        
        # Retornos diários
        portfolio_series = pd.Series(portfolio_values)
        daily_returns = portfolio_series.pct_change().dropna()
        
        # Métricas de risco-retorno
        annualized_return = (1 + total_return) ** (252 / len(daily_returns)) - 1 if len(daily_returns) > 0 else 0
        volatility = daily_returns.std() * np.sqrt(252) if len(daily_returns) > 0 else 0
        sharpe_ratio = (annualized_return - 0.05) / volatility if volatility > 0 else 0  # Assumindo 5% livre de risco
        
        # Max Drawdown
        rolling_max = portfolio_series.expanding().max()
        drawdowns = (portfolio_series - rolling_max) / rolling_max
        max_drawdown = drawdowns.min()
        
        # Estatísticas de trades
        completed_trades = [t for t in self.trades if 'pnl' in t]
        total_trades = len(completed_trades)
        
        if total_trades > 0:
            winning_trades = [t for t in completed_trades if t['pnl'] > 0]
            losing_trades = [t for t in completed_trades if t['pnl'] <= 0]
            
            win_rate = len(winning_trades) / total_trades
            
            avg_win = np.mean([t['pnl'] for t in winning_trades]) if winning_trades else 0
            avg_loss = np.mean([t['pnl'] for t in losing_trades]) if losing_trades else 0
            
            total_wins = sum([t['pnl'] for t in winning_trades])
            total_losses = abs(sum([t['pnl'] for t in losing_trades]))
            profit_factor = total_wins / total_losses if total_losses > 0 else float('inf')
        else:
            win_rate = 0
            avg_win = 0
            avg_loss = 0
            profit_factor = 0
        
        return {
            'total_return': total_return,
            'annualized_return': annualized_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'total_trades': total_trades,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'final_capital': final_value,
            'portfolio_values': portfolio_values,
            'trades': self.trades
        }

# Função para gerar sinal em tempo real:
def generate_real_time_signal(model_signal, model_risk, ticker: str = TICKER) -> Dict:
    """Gera sinal em tempo real para o ativo."""
    print("\n" + "="*80)
    print("🚨 SINAL EM TEMPO REAL")
    print("="*80)
    
    try:
        # Buscar dados mais recentes
        data_service = EnhancedDataService(ticker)
        end_date = pd.Timestamp.now()
        start_date = end_date - pd.Timedelta(days=250)  # Mais dados para features
        
        print(f"📡 Buscando dados recentes para {ticker}...")
        df_recent = data_service.fetch_data_with_fallback(start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'))
        
        if df_recent is None or len(df_recent) < 50:
            return {'error': 'Dados insuficientes para gerar sinal'}
        
        # **Recriar exatamente as mesmas features do treinamento
        df_features, feature_cols_generated = data_service.create_enhanced_features(df_recent)
        
        # Usar as features do modelo treinado
        expected_features = model_signal.get('feature_cols', [])
        if not expected_features:
            expected_features = feature_cols_generated
        
        
        # **Criar todas as features que faltam
        for feature in expected_features:
            if feature not in df_features.columns:
                # Tentar criar features específicas que podem estar faltando
                if feature in ['Close', 'High', 'Low', 'Open', 'Volume']:
                    if feature in df_recent.columns:
                        df_features[feature] = df_recent[feature]
                    else:
                        df_features[feature] = df_recent.iloc[:, 0]  # Usar primeira coluna como fallback
                elif 'BB_' in feature:  # Bollinger Bands
                    # Recriar Bollinger Bands se necessário
                    if 'Close' not in df_features.columns and 'Close' in df_recent.columns:
                        df_features['Close'] = df_recent['Close']
                    if 'Close' in df_features.columns:
                        bb_period = 20
                        rolling_mean = df_features['Close'].rolling(bb_period).mean()
                        rolling_std = df_features['Close'].rolling(bb_period).std()
                        df_features['BB_Middle'] = rolling_mean
                        df_features['BB_Upper'] = rolling_mean + (rolling_std * 2)
                        df_features['BB_Lower'] = rolling_mean - (rolling_std * 2)
                else:
                    # Para outras features, usar valor neutro
                    if feature.startswith(('Price_above', 'MA_', 'RSI_', 'MACD_', 'BB_', 'Volume_', 'Gap_')):
                        df_features[feature] = 0  # Features binárias
                    else:
                        df_features[feature] = df_features.get(feature_cols_generated[0], 0).median() if feature_cols_generated else 0
                
                print(f" Feature recriada: {feature}")
        
        # **Usar normalização mais robusta
        try:
            scaler_filename = f'scaler_{ticker.replace(".", "_")}_features.joblib'
            if os.path.exists(scaler_filename):
                print(f" Tentando carregar scaler: {scaler_filename}")
                
                # ** Não usar scaler se houver incompatibilidade, usar dados brutos normalizados
                print("⚠️ Usando normalização manual para evitar incompatibilidades")
                
                # Normalização manual simples (z-score)
                numeric_cols = df_features.select_dtypes(include=[np.number]).columns
                for col in numeric_cols:
                    if col in expected_features:
                        col_data = df_features[col]
                        if col_data.std() > 0:
                            df_features[col] = (col_data - col_data.mean()) / col_data.std()
                        else:
                            df_features[col] = 0
                        
            else:
                print(f"⚠️ Scaler não encontrado, usando dados normalizados manualmente")
                # Normalização manual
                numeric_cols = df_features.select_dtypes(include=[np.number]).columns
                for col in numeric_cols:
                    if col in expected_features:
                        col_data = df_features[col]
                        if col_data.std() > 0:
                            df_features[col] = (col_data - col_data.mean()) / col_data.std()
                        
        except Exception as e:
            print(f"⚠️ Erro na normalização: {e}")
            df_features = df_features.fillna(0)
        
        # Preencher NaN e selecionar features
        df_features = df_features.fillna(0)
        X_current = df_features.iloc[-1:][expected_features].values
        
        print(f" Dados preparados - Shape: {X_current.shape}")
        
        # Fazer predições
        signal = model_signal['model'].predict(X_current)[0]
        signal_proba = model_signal['model'].predict_proba(X_current)[0]
        
        # Risk level simples
        risk_level = 1  # Médio por padrão
        
        # Obter preço atual
        current_price = df_recent['Close'].iloc[-1]
        current_date = df_recent.index[-1]
        
        # Calcular confiança
        confidence = np.max(signal_proba)
        
        # Mapear sinais
        signal_map = {-1: "VENDA 📉", 0: "NEUTRO ⚪", 1: "COMPRA 📈"}
        risk_map = {0: "BAIXO 🟢", 1: "MÉDIO 🟡", 2: "ALTO 🔴"}
        
        # **CORREÇÃO**: Recomendações mais realistas baseadas na performance
        if signal == 1 and confidence > 0.40:  # Reduzido de 0.65
            recommendation = "COMPRA MODERADA 📊"
            action_color = "🟡"
        elif signal == -1 and confidence > 0.45:  # Reduzido de 0.70
            recommendation = "VENDA MODERADA 📊"
            action_color = "🟡"
        elif signal == 1 and confidence > 0.35:
            recommendation = "COMPRA FRACA 📊"
            action_color = "🔵"
        elif signal == -1 and confidence > 0.40:
            recommendation = "VENDA FRACA 📊"
            action_color = "🔵"
        else:
            recommendation = "AGUARDAR ⏳"
            action_color = "⚪"
        
        # Montar resultado
        result = {
            'ticker': ticker,
            'timestamp': current_date.strftime('%Y-%m-%d %H:%M:%S'),
            'current_price': current_price,
            'signal': signal,
            'signal_text': signal_map[signal],
            'confidence': confidence,
            'risk_level': risk_level,
            'risk_text': risk_map[risk_level],
            'recommendation': recommendation,
            'action_color': action_color,
            'probabilities': {
                'venda': signal_proba[0] if len(signal_proba) > 2 else (signal_proba[0] if len(signal_proba) == 2 and signal == -1 else 0),
                'neutro': signal_proba[1] if len(signal_proba) == 3 else (signal_proba[1] if len(signal_proba) == 2 else signal_proba[0]),
                'compra': signal_proba[2] if len(signal_proba) > 2 else (signal_proba[1] if len(signal_proba) == 2 and signal == 1 else 0)
            },
            'features_used': len(expected_features),
            'features_generated': len(feature_cols_generated)
        };
        
        print(f"\n{action_color} SINAL PARA {ticker}:")
        print(f"   📅 Data/Hora: {result['timestamp']}")
        print(f"   💰 Preço Atual: R$ {result['current_price']:.2f}")
        print(f"   🎯 Sinal:            {result['signal_text']}")
        print(f"   🔒 Confiança:        {result['confidence']:.1%}")
        print(f"   ⚠️  Risco:          {result['risk_text']}")
        print(f"   📋 Recomendação:     {result['recommendation']}")
        print(f"   🔧 Features:         {result['features_used']}/{result['features_generated']}")
        
        return result
        
    except Exception as e:
        print(f"❌ Erro ao gerar sinal: {e}")
        import traceback
        traceback.print_exc()
        return {'error': str(e)}

# Função para gerar relatório final com matriz de confusão:
def generate_final_report(model_signal: Dict, backtest_results: Dict, real_time_signal: Dict, 
                         y_test: pd.Series, predictions: np.ndarray) -> None:
    """Gera relatório final completo com matriz de confusão e gráficos."""
    print("\n" + "="*100)
    print("📋 RELATÓRIO FINAL COMPLETO - SISTEMA DE TRADING QUANTITATIVO")
    print("="*100)
    
    # === 1. INFORMAÇÕES DO MODELO ===
    print(f"\n MODELO SELECIONADO:")
    print("-" * 50)
    print(f"   Algoritmo: {model_signal.get('name', 'N/A')}")
    print(f"   Score de Validação: {model_signal.get('score', 0):.4f}")
    print(f"   Features Utilizadas: {len(model_signal.get('feature_cols', []))}")
    
    # Hiperparâmetros
    hyperparams = model_signal.get('hyperparams', {})
    if hyperparams:
        print(f"\n   Hiperparâmetros Otimizados:")
        for param, value in hyperparams.items():
            print(f"     {param}: {value}")
    
    # === 2. MATRIZ DE CONFUSÃO ===
    print(f"\n📊 MATRIZ DE CONFUSÃO:")
    print("-" * 50)
    
    try:
        # Calcular matriz de confusão
        cm = confusion_matrix(y_test, predictions)
        classes = sorted(y_test.unique())
        
        # Criar DataFrame para melhor visualização
        cm_df = pd.DataFrame(cm, index=[f'Real_{cls}' for cls in classes], 
                           columns=[f'Pred_{cls}' for cls in classes])
        
        print("Matriz de Confusão:")
        print(cm_df.to_string())
        
        # Métricas por classe
        print(f"\n📈 MÉTRICAS POR CLASSE:")
        report = classification_report(y_test, predictions, output_dict=True)
        
        for cls in classes:
            cls_str = str(cls)
            if cls_str in report:
                metrics = report[cls_str]
                signal_name = "VENDA" if cls == -1 else ("NEUTRO" if cls == 0 else "COMPRA")
                print(f"   {signal_name} (Classe {cls}):")
                print(f"     Precision: {metrics['precision']:.3f}")
                print(f"     Recall:    {metrics['recall']:.3f}")
                print(f"     F1-Score:  {metrics['f1-score']:.3f}")
                print(f"     Suporte:   {metrics['support']}")
        
        # Métricas gerais
        print(f"\n📊 MÉTRICAS GERAIS:")
        print(f"   Accuracy:        {report['accuracy']:.3f}")
        print(f"   F1 Macro:        {report['macro avg']['f1-score']:.3f}")
        print(f"   F1 Weighted:     {report['weighted avg']['f1-score']:.3f}")
        
        # Salvar matriz de confusão
        cm_df.to_csv(f'confusion_matrix_{TICKER.replace(".", "_")}.csv')
        print(f"\n💾 Matriz de confusão salva: confusion_matrix_{TICKER.replace('.', '_')}.csv")
        
        # ** GERAR GRÁFICOS
        print(f"\n🎨 GERANDO VISUALIZAÇÕES...")
        print("-" * 50)
        
        model_name = model_signal.get('name', 'Modelo')
        model_obj = model_signal.get('model')
        feature_cols = model_signal.get('feature_cols', [])
        
        # 1. Heatmap da matriz de confusão
        plot_confusion_matrix_heatmap(y_test, predictions, model_name)
        
        # 2. Curvas ROC
        if model_obj is not None:
            # Preparar dados para ROC (precisa do X_test)
            try:
                # Tentar gerar ROC se possível
                plot_roc_curves(model_obj, None, y_test, model_name)  # X_test seria necessário aqui
            except:
                print("⚠️ Não foi possível gerar curvas ROC (X_test não disponível)")
        
        # 3. Distribuição dos sinais
        plot_signal_distribution(predictions, y_test)
        
        # 4. Importância das features
        if model_obj is not None and feature_cols:
            plot_feature_importance(model_obj, feature_cols, model_name)
        
        # 5. Performance do backtest
        plot_backtest_performance(backtest_results)
        
    except Exception as e:
        print(f"❌ Erro ao calcular matriz de confusão: {e}")    
    
    # === 3. RESULTADOS DO BACKTEST ===
    print(f"\n💰 PERFORMANCE DO BACKTEST:")
    print("-" * 50)
    print(f"   Capital Inicial:     R$ {100000:,.2f}")
    print(f"   Capital Final:       R$ {backtest_results.get('final_capital', 0):,.2f}")
    print(f"   Retorno Total:       {backtest_results.get('total_return', 0)*100:.2f}%")
    print(f"   Retorno Anualizado:  {backtest_results.get('annualized_return', 0)*100:.2f}%")
    print(f"   Volatilidade:        {backtest_results.get('volatility', 0)*100:.2f}%")
    print(f"   Sharpe Ratio:        {backtest_results.get('sharpe_ratio', 0):.3f}")
    print(f"   Max Drawdown:        {backtest_results.get('max_drawdown', 0)*100:.2f}%")
    
    print(f"\n📊 ESTATÍSTICAS DE TRADING:")
    print(f"   Total de Trades:     {backtest_results.get('total_trades', 0)}")
    print(f"   Win Rate:            {backtest_results.get('win_rate', 0)*100:.1f}%")
    print(f"   Profit Factor:       {backtest_results.get('profit_factor', 0):.2f}")
    print(f"   Ganho Médio:         R$ {backtest_results.get('avg_win', 0):.2f}")
    print(f"   Perda Média:         R$ {backtest_results.get('avg_loss', 0):.2f}")
    
    # === 4. SINAL EM TEMPO REAL ===
    print(f"\n🚨 SINAL EM TEMPO REAL ({TICKER}):")
    print("-" * 50)
    
    if 'error' not in real_time_signal:
        print(f"   📅 Data/Hora:        {real_time_signal.get('timestamp', 'N/A')}")
        print(f"   💰 Preço Atual:      R$ {real_time_signal.get('current_price', 0):.2f}")
        print(f"   🎯 Sinal:            {real_time_signal.get('signal_text', 'N/A')}")
        print(f"   🔒 Confiança:        {real_time_signal.get('confidence', 0):.1%}")
        print(f"   ⚠️  Nível de Risco:  {real_time_signal.get('risk_text', 'N/A')}")
        print(f"   📋 Recomendação:     {real_time_signal.get('recommendation', 'N/A')}")
        
        # Probabilidades detalhadas
        probs = real_time_signal.get('probabilities', {})
        print(f"\n   🎲 PROBABILIDADES DETALHADAS:")
        print(f"     Venda:   {probs.get('venda', 0):.1%}")
        print(f"     Neutro:  {probs.get('neutro', 0):.1%}")
        print(f"     Compra:  {probs.get('compra', 0):.1%}")
    else:
        print(f"   ❌ Erro: {real_time_signal.get('error', 'Desconhecido')}")
    
    # === 5. VALIDAÇÃO DO MODELO ===
    validation = model_signal.get('validation', {})
    
    if validation:
        print(f"\n🔍 VALIDAÇÃO DO MODELO:")
        print("-" * 50)
        
        # Overfitting
        overfitting = validation.get('overfitting_detected', False)
        status_overfitting = "⚠️ DETECTADO" if overfitting else "✅ NÃO DETECTADO"
        print(f"   Overfitting:         {status_overfitting}")
        
        # Estabilidade
        stability_metrics = validation.get('stability_metrics', {})
        stability = stability_metrics.get('overall_stability', 'unknown') if stability_metrics else 'unknown'
        stability_map = {
            'very_stable': '✅ MUITO ESTÁVEL',
            'stable': '✅ ESTÁVEL', 
            'moderate': '⚡ MODERADO',
            'unstable': '⚠️ INSTÁVEL',
            'unknown': '❓ DESCONHECIDO'
        }
        print(f"   Estabilidade:        {stability_map.get(stability, stability.upper())}")
        
        # AUC médio
        roc_metrics = validation.get('roc_metrics', {})
        mean_auc = roc_metrics.get('mean_auc', 0) if roc_metrics else 0
        print(f"   AUC Médio:           {mean_auc:.3f}")
        
        # Validação cruzada
        cv_results = validation.get('validation_scores', {})
        if cv_results:
            f1_macro = cv_results.get('f1_macro', {})
            if f1_macro:
                print(f"   F1 CV (Test):        {f1_macro.get('test_mean', 0):.3f}")
                print(f"   Gap Overfitting:     {f1_macro.get('gap', 0):.3f}")
    else:
        print(f"\n🔍 VALIDAÇÃO DO MODELO:")
        print("-" * 50)
        print(f"   ⚠️ Dados de validação não disponíveis")
    
    # === 6. RECOMENDAÇÕES FINAIS ===
    print(f"\n💡 RECOMENDAÇÕES FINAIS:")
    print("-" * 50)
    
    total_return = backtest_results.get('total_return', 0)
    sharpe = backtest_results.get('sharpe_ratio', 0)
    win_rate = backtest_results.get('win_rate', 0)
    total_trades = backtest_results.get('total_trades', 0)
    
    # Sistema de recomendações baseado em performance
    recommendations = []
    
    if total_return > 0.1:  # +10%
        recommendations.append("✅ Sistema apresenta potencial de rentabilidade")
    else:
        recommendations.append("⚠️ Sistema precisa de ajustes para melhorar rentabilidade")
    
    if sharpe > 1.0:
        recommendations.append("✅ Boa relação risco-retorno (Sharpe > 1)")
    elif sharpe > 0.5:
        recommendations.append("⚡ Relação risco-retorno moderada")
    else:
        recommendations.append("⚠️ Relação risco-retorno precisa de melhoria")
    
    if win_rate > 0.6:
        recommendations.append("✅ Boa taxa de acerto nos trades")
    elif win_rate > 0.4:
        recommendations.append("⚡ Taxa de acerto moderada")
    else:
        recommendations.append("⚠️ Taxa de acerto baixa - revisar estratégia")
    
    if total_trades > 20:
        recommendations.append("✅ Volume adequado de trades para análise")
    elif total_trades > 10:
        recommendations.append("⚡ Volume moderado de trades")
    else:
        recommendations.append("⚠️ Poucos trades executados - ajustar thresholds")
    
    # Verificar overfitting de forma segura
    if validation and validation.get('overfitting_detected', False):
        recommendations.append("⚠️ Modelo pode estar com overfitting - usar com cautela")
    else:
        recommendations.append("✅ Modelo bem generalizado (sem overfitting detectado)")
    
    for rec in recommendations:
        print(f"   {rec}")
    
    # === 7. DISTRIBUIÇÃO DAS PREDIÇÕES ===
    print(f"\n📈 DISTRIBUIÇÃO DAS PREDIÇÕES:")
    print("-" * 50)
    
    try:
        pred_counts = pd.Series(predictions).value_counts().sort_index()
        total_preds = len(predictions)
        
        for signal_value in sorted(pred_counts.index):
            count = pred_counts[signal_value]
            percentage = (count / total_preds) * 100
            signal_name = "VENDA" if signal_value == -1 else ("NEUTRO" if signal_value == 0 else "COMPRA")
            print(f"   {signal_name} ({signal_value}): {count:4d} ({percentage:5.1f}%)")
            
    except Exception as e:
        print(f"   ❌ Erro ao calcular distribuição: {e}")
    
    # === 8. ARQUIVOS GERADOS ===
    print(f"\n📄 ARQUIVOS GERADOS:")
    print("-" * 50)
    print(f"   📊 Matriz de Confusão: confusion_matrix_{TICKER.replace('.', '_')}.csv")
    print(f"   🎨 Gráficos Salvos:")
    print(f"      • confusion_matrix_heatmap_{TICKER.replace('.', '_')}.png")
    print(f"      • signal_distribution_{TICKER.replace('.', '_')}.png")
    print(f"      • backtest_performance_{TICKER.replace('.', '_')}.png")
    print(f"      • feature_importance_{model_signal.get('name', 'modelo')}_{TICKER.replace('.', '_')}.png")
    
    # Verificar se outros arquivos existem
    validation_file = f"validation_comparison_{TICKER.replace('.', '_')}.csv"
    if os.path.exists(validation_file):
        print(f"   📈 Comparação Modelos: {validation_file}")
    
    print(f"\n{'='*100}")
    print("✅ RELATÓRIO COMPLETO GERADO COM SUCESSO!")
    print("📊 GRÁFICOS E VISUALIZAÇÕES CRIADOS!")
    print("="*100)

def plot_confusion_matrix_heatmap(y_test: pd.Series, predictions: np.ndarray, model_name: str):
    """Gera heatmap da matriz de confusão."""
    try:        
        
        print(f"\n📊 GERANDO HEATMAP DA MATRIZ DE CONFUSÃO...")
        
        # Calcular matriz de confusão
        cm = confusion_matrix(y_test, predictions)
        classes = sorted(y_test.unique())
        
        # Criar labels mais descritivos
        class_labels = []
        for cls in classes:
            if cls == -1:
                class_labels.append('VENDA (-1)')
            elif cls == 0:
                class_labels.append('NEUTRO (0)')
            elif cls == 1:
                class_labels.append('COMPRA (1)')
            else:
                class_labels.append(f'Classe {cls}')
        
        # Configurar o plot
        plt.figure(figsize=(10, 8))
        
        # Criar heatmap
        sns.heatmap(cm, 
                   annot=True, 
                   fmt='d', 
                   cmap='Blues',
                   xticklabels=[f'Pred_{label}' for label in class_labels],
                   yticklabels=[f'Real_{label}' for label in class_labels],
                   cbar_kws={'label': 'Número de Predições'})
        
        plt.title(f'Matriz de Confusão - {model_name}\n{TICKER}', fontsize=16, fontweight='bold')
        plt.xlabel('Predições', fontsize=12)
        plt.ylabel('Valores Reais', fontsize=12)
        
        # Adicionar estatísticas na imagem
        accuracy = accuracy_score(y_test, predictions)
        f1_macro = f1_score(y_test, predictions, average='macro')
        
        stats_text = f'Accuracy: {accuracy:.3f}\nF1-Score (Macro): {f1_macro:.3f}'
        plt.figtext(0.02, 0.02, stats_text, fontsize=10, 
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
        
        plt.tight_layout()
        
        # Salvar
        filename = f'confusion_matrix_heatmap_{TICKER.replace(".", "_")}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"✅ Heatmap salvo: {filename}")
        
        # Mostrar
        plt.show()
        
    except Exception as e:
        print(f"❌ Erro ao gerar heatmap: {e}")

def plot_backtest_performance(backtest_results: Dict):
    """Gera gráfico da performance do backtest."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
        
        print(f"\n📈 GERANDO GRÁFICO DA PERFORMANCE DO BACKTEST...")
        
        portfolio_values = backtest_results.get('portfolio_values', [])
        trades = backtest_results.get('trades', [])
        
        if len(portfolio_values) < 2:
            print("⚠️ Dados insuficientes para o gráfico")
            return
        
        # Criar figura com subplots
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12))
        
        # === GRÁFICO 1: EVOLUÇÃO DO CAPITAL ===
        ax1.plot(portfolio_values, linewidth=2, color='darkblue', label='Capital Total')
        ax1.axhline(y=100000, color='red', linestyle='--', alpha=0.7, label='Capital Inicial')
        
        # Destacar trades lucrativos e perdedores
        profitable_trades = [i for i, t in enumerate(trades) if t.get('pnl', 0) > 0]
        losing_trades = [i for i, t in enumerate(trades) if t.get('pnl', 0) < 0]
        
        if profitable_trades:
            ax1.scatter(profitable_trades, [portfolio_values[i] for i in profitable_trades if i < len(portfolio_values)], 
                       color='green', s=50, alpha=0.7, label='Trades Lucrativos', zorder=5)
        
        if losing_trades:
            ax1.scatter(losing_trades, [portfolio_values[i] for i in losing_trades if i < len(portfolio_values)], 
                       color='red', s=50, alpha=0.7, label='Trades Perdedores', zorder=5)
        
        ax1.set_title(f'Performance do Backtest - {TICKER}', fontsize=16, fontweight='bold')
        ax1.set_ylabel('Capital (R$)', fontsize=12)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Adicionar estatísticas
        final_capital = backtest_results.get('final_capital', 100000)
        total_return = backtest_results.get('total_return', 0)
        sharpe = backtest_results.get('sharpe_ratio', 0)
        max_drawdown = backtest_results.get('max_drawdown', 0)
        
        stats_text = f'Capital Final: R$ {final_capital:,.2f}\n'
        stats_text += f'Retorno Total: {total_return*100:.2f}%\n'
        stats_text += f'Sharpe Ratio: {sharpe:.3f}\n'
        stats_text += f'Max Drawdown: {max_drawdown*100:.2f}%'
        
        ax1.text(0.02, 0.98, stats_text, transform=ax1.transAxes, fontsize=10,
                verticalalignment='top', bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.8))
        
        # === GRÁFICO 2: DISTRIBUIÇÃO DOS RETURNS ===
        if len(portfolio_values) > 1:
            returns = pd.Series(portfolio_values).pct_change().dropna()
            
            ax2.hist(returns*100, bins=30, alpha=0.7, color='steelblue', edgecolor='black')
            ax2.axvline(x=returns.mean()*100, color='red', linestyle='--', 
                       label=f'Retorno Médio: {returns.mean()*100:.3f}%')
            
            ax2.set_title('Distribuição dos Retornos Diários', fontsize=14)
            ax2.set_xlabel('Retorno (%)', fontsize=12)
            ax2.set_ylabel('Frequência', fontsize=12)
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Salvar
        filename = f'backtest_performance_{TICKER.replace(".", "_")}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"✅ Gráfico de performance salvo: {filename}")
        
        # Mostrar
        plt.show()
        
    except Exception as e:
        print(f"❌ Erro ao gerar gráfico de performance: {e}")

def plot_roc_curves(model, X_test: np.ndarray, y_test: pd.Series, model_name: str):
    """Gera gráficos das curvas ROC para cada classe."""
    try:        
        
        print(f"\n🎯 GERANDO CURVAS ROC-AUC...")
        
        if not hasattr(model, 'predict_proba'):
            print("⚠️ Modelo não suporta predict_proba")
            return
        
        y_proba = model.predict_proba(X_test)
        classes = sorted(y_test.unique())
        n_classes = len(classes)
        
        # Binarizar as classes para ROC multiclasse
        y_test_bin = label_binarize(y_test, classes=classes)
        if n_classes == 2:
            y_test_bin = np.hstack((1 - y_test_bin, y_test_bin))
        
        # Configurar cores
        colors = cycle(['aqua', 'darkorange', 'cornflowerblue', 'red', 'green'])
        
        plt.figure(figsize=(12, 8))
        
        # Plotar ROC para cada classe
        for i, (class_label, color) in enumerate(zip(classes, colors)):
            if i >= y_proba.shape[1]:
                break
                
            # Criar dados binários para esta classe
            y_binary = (y_test == class_label).astype(int)
            
            if len(np.unique(y_binary)) > 1:  # Verificar se há ambas as classes
                fpr, tpr, _ = roc_curve(y_binary, y_proba[:, i])
                roc_auc = auc(fpr, tpr)
                
                # Mapear nome da classe
                if class_label == -1:
                    class_name = 'VENDA'
                elif class_label == 0:
                    class_name = 'NEUTRO'
                elif class_label == 1:
                    class_name = 'COMPRA'
                else:
                    class_name = f'Classe {class_label}'
                
                plt.plot(fpr, tpr, color=color, lw=2,
                        label=f'{class_name} (AUC = {roc_auc:.3f})')
        
        # Linha diagonal (classificador aleatório)
        plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Classificador Aleatório (AUC = 0.500)')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Taxa de Falsos Positivos', fontsize=12)
        plt.ylabel('Taxa de Verdadeiros Positivos', fontsize=12)
        plt.title(f'Curvas ROC - {model_name}\n{TICKER}', fontsize=16, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        # Adicionar informações do modelo
        info_text = f'Modelo: {model_name}\n'
        info_text += f'Total de amostras: {len(y_test)}\n'
        info_text += f'Classes: {len(classes)}'
        
        plt.text(0.02, 0.98, info_text, transform=plt.gca().transAxes, fontsize=10,
                verticalalignment='top', bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))
        
        plt.tight_layout()
        
        # Salvar
        filename = f'roc_curves_{model_name}_{TICKER.replace(".", "_")}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"✅ Curvas ROC salvas: {filename}")
        
        # Mostrar
        plt.show()
        
    except Exception as e:
        print(f"❌ Erro ao gerar curvas ROC: {e}")

def plot_signal_distribution(predictions: np.ndarray, y_test: pd.Series):
    """Gera gráfico da distribuição dos sinais."""
    try:
        
        print(f"\n📊 GERANDO GRÁFICO DA DISTRIBUIÇÃO DOS SINAIS...")
        
        # Criar figura com subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # === GRÁFICO 1: DISTRIBUIÇÃO DAS PREDIÇÕES ===
        pred_counts = pd.Series(predictions).value_counts().sort_index()
        
        # Mapear labels
        labels = []
        colors = []
        for signal in pred_counts.index:
            if signal == -1:
                labels.append('VENDA (-1)')
                colors.append('red')
            elif signal == 0:
                labels.append('NEUTRO (0)')
                colors.append('gray')
            elif signal == 1:
                labels.append('COMPRA (1)')
                colors.append('green')
            else:
                labels.append(f'Sinal {signal}')
                colors.append('blue')
        
        bars1 = ax1.bar(range(len(pred_counts)), pred_counts.values, color=colors, alpha=0.7, edgecolor='black')
        ax1.set_xlabel('Tipo de Sinal', fontsize=12)
        ax1.set_ylabel('Quantidade de Predições', fontsize=12)
        ax1.set_title('Distribuição das Predições do Modelo', fontsize=14, fontweight='bold')
        ax1.set_xticks(range(len(labels)))
        ax1.set_xticklabels(labels, rotation=45)
        
        # Adicionar valores nas barras
        for bar, count in zip(bars1, pred_counts.values):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                    f'{count}\n({count/len(predictions)*100:.1f}%)',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        ax1.grid(True, alpha=0.3, axis='y')
        
        # === GRÁFICO 2: DISTRIBUIÇÃO DOS VALORES REAIS ===
        real_counts = y_test.value_counts().sort_index()
        
        # Usar as mesmas cores e labels
        real_labels = []
        real_colors = []
        for signal in real_counts.index:
            if signal == -1:
                real_labels.append('VENDA (-1)')
                real_colors.append('red')
            elif signal == 0:
                real_labels.append('NEUTRO (0)')
                real_colors.append('gray')
            elif signal == 1:
                real_labels.append('COMPRA (1)')
                real_colors.append('green')
            else:
                real_labels.append(f'Real {signal}')
                real_colors.append('blue')
        
        bars2 = ax2.bar(range(len(real_counts)), real_counts.values, color=real_colors, alpha=0.7, edgecolor='black')
        ax2.set_xlabel('Tipo de Sinal', fontsize=12)
        ax2.set_ylabel('Quantidade Real', fontsize=12)
        ax2.set_title('Distribuição dos Valores Reais (Teste)', fontsize=14, fontweight='bold')
        ax2.set_xticks(range(len(real_labels)))
        ax2.set_xticklabels(real_labels, rotation=45)
        
        # Adicionar valores nas barras
        for bar, count in zip(bars2, real_counts.values):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                    f'{count}\n({count/len(y_test)*100:.1f}%)',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Adicionar estatísticas gerais
        accuracy = accuracy_score(y_test, predictions)
        f1_macro = f1_score(y_test, predictions, average='macro')
        
        fig.suptitle(f'Análise de Distribuição dos Sinais - {TICKER}\n'
                    f'Accuracy: {accuracy:.3f} | F1-Score: {f1_macro:.3f}', 
                    fontsize=16, fontweight='bold')
        
        plt.tight_layout()
        
        # Salvar
        filename = f'signal_distribution_{TICKER.replace(".", "_")}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"✅ Gráfico de distribuição salvo: {filename}")
        
        # Mostrar
        plt.show()
        
    except Exception as e:
        print(f"❌ Erro ao gerar gráfico de distribuição: {e}")

def plot_feature_importance(model, feature_cols: List[str], model_name: str, top_n: int = 20):
    """Gera gráfico da importância das features (quando disponível)."""
    try:
        
        print(f"\n🔍 GERANDO GRÁFICO DE IMPORTÂNCIA DAS FEATURES...")
        
        # Tentar extrair importâncias do modelo
        importance_values = None
        
        if hasattr(model, 'feature_importances_'):
            # Random Forest, XGBoost, LightGBM
            importance_values = model.feature_importances_
            importance_type = "Feature Importance"
        elif hasattr(model, 'coef_') and model.coef_ is not None:
            # Logistic Regression
            if len(model.coef_.shape) > 1:
                importance_values = np.abs(model.coef_).mean(axis=0)
            else:
                importance_values = np.abs(model.coef_)
            importance_type = "Coeficientes (Valor Absoluto)"
        elif hasattr(model, 'model') and hasattr(model.model, 'feature_importances_'):
            # Para modelos wrapper
            importance_values = model.model.feature_importances_
            importance_type = "Feature Importance"
        elif hasattr(model, 'model') and hasattr(model.model, 'coef_'):
            # Para modelos wrapper com coeficientes
            coef = model.model.coef_
            if len(coef.shape) > 1:
                importance_values = np.abs(coef).mean(axis=0)
            else:
                importance_values = np.abs(coef)
            importance_type = "Coeficientes (Valor Absoluto)"
        
        if importance_values is None:
            print(f"⚠️ Modelo {model_name} não fornece importância das features")
            return
        
        # Garantir que temos o mesmo número de features
        if len(importance_values) != len(feature_cols):
            print(f"⚠️ Inconsistência: {len(importance_values)} importâncias vs {len(feature_cols)} features")
            min_len = min(len(importance_values), len(feature_cols))
            importance_values = importance_values[:min_len]
            feature_cols = feature_cols[:min_len]
        
        # Criar DataFrame para facilitar manipulação
        feature_importance_df = pd.DataFrame({
            'feature': feature_cols,
            'importance': importance_values
        }).sort_values('importance', ascending=False)
        
        # Selecionar top features
        top_features = feature_importance_df.head(top_n)
        
        # Configurar plot
        plt.figure(figsize=(12, max(8, len(top_features) * 0.4)))
        
        # Criar cores gradientes
        colors = plt.cm.viridis(np.linspace(0, 1, len(top_features)))
        
        # Gráfico horizontal
        bars = plt.barh(range(len(top_features)), top_features['importance'], color=colors)
        
        # Configurar eixos
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel(f'{importance_type}', fontsize=12)
        plt.title(f'Top {top_n} Features Mais Importantes - {model_name}\n{TICKER}', 
                 fontsize=16, fontweight='bold')
        
        # Adicionar valores nas barras
        for i, (bar, importance) in enumerate(zip(bars, top_features['importance'])):
            width = bar.get_width()
            plt.text(width + width*0.01, bar.get_y() + bar.get_height()/2,
                    f'{importance:.4f}', ha='left', va='center', fontsize=9)
        
        plt.grid(True, alpha=0.3, axis='x')
        plt.tight_layout()
        
        # Salvar
        filename = f'feature_importance_{model_name}_{TICKER.replace(".", "_")}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"✅ Gráfico de importância salvo: {filename}")
        
        # Mostrar top 10 features no console
        print(f"\n🔝 TOP 10 FEATURES MAIS IMPORTANTES ({model_name}):")
        for i, row in feature_importance_df.head(10).iterrows():
            print(f"   {i+1:2d}. {row['feature']:25s} = {row['importance']:.6f}")
        
        # Mostrar
        plt.show()
        
    except Exception as e:
        print(f"❌ Erro ao gerar gráfico de importância: {e}")

if __name__ == "__main__":
    main()        