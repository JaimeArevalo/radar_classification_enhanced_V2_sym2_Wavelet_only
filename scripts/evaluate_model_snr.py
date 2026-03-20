#!/usr/bin/env python3
"""
Evaluador de modelo por niveles SNR
Evalúa el rendimiento del modelo en diferentes niveles de SNR
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import logging
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow import keras

# Agregar src al path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_loader import DataLoader

# Configurar logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SNREvaluator:
    def __init__(self, model_path, dataset_path, output_dir):
        """
        Inicializar evaluador SNR
        
        Args:
            model_path (str): Ruta al modelo entrenado
            dataset_path (str): Ruta al dataset HDF5
            output_dir (str): Directorio de salida para resultados
        """
        self.model_path = model_path
        self.dataset_path = dataset_path
        self.output_dir = output_dir
        
        # Crear directorio de salida
        os.makedirs(output_dir, exist_ok=True)
        
        # Cargar modelo
        self.model = self._load_model()
        
        # Inicializar data loader
        self.data_loader = DataLoader(
            train_dataset_path=dataset_path,
            data_percentage=1.0,
            samples_per_class=25,
            combine_am=True
        )
        
        # Niveles SNR a evaluar: SIEMPRE de -20 a 18 en pasos de 2
        self.snr_levels = list(range(-20, 20, 2))
        logger.info(f"Niveles SNR a evaluar (forzados): {self.snr_levels}")
        
        # Label encoder
        self.label_encoder = LabelEncoder()
        
        logger.info(f"SNREvaluator inicializado")
        logger.info(f"Modelo: {model_path}")
        logger.info(f"Dataset: {dataset_path}")
        logger.info(f"Niveles SNR a evaluar: {self.snr_levels}")
    
    def _load_model(self):
        """Cargar modelo Keras"""
        try:
            model = keras.models.load_model(self.model_path)
            logger.info(f"Modelo cargado exitosamente: {self.model_path}")
            return model
        except Exception as e:
            logger.error(f"Error cargando modelo: {e}")
            raise
    
    def evaluate_snr_level(self, snr_level, max_samples_per_class=50):
        """
        Evaluar modelo en un nivel SNR específico
        
        Args:
            snr_level (float): Nivel SNR en dB
            max_samples_per_class (int): Máximo muestras por clase
            
        Returns:
            dict: Métricas de rendimiento
        """
        logger.info(f"Evaluando SNR: {snr_level} dB")
        
        # Cargar datos para SNR específico
        X, y = self.data_loader.load_data_by_snr(snr_level, max_samples_per_class)
        
        if X is None or y is None:
            logger.warning(f"No hay datos disponibles para SNR: {snr_level} dB")
            return {
                'snr_level': snr_level,
                'accuracy': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'f1_score': 0.0,
                'loss': float('inf'),
                'num_samples': 0,
                'class_distribution': {},
                'error': 'No data available'
            }
        
        # Preparar labels
        if not hasattr(self.label_encoder, 'classes_'):
            self.label_encoder.fit(y)
        
        y_encoded = self.label_encoder.transform(y)
        
        # Evaluar modelo
        try:
            # Predicciones
            predictions = self.model.predict(X, verbose=0)
            y_pred = np.argmax(predictions, axis=1)
            
            # Métricas
            accuracy = accuracy_score(y_encoded, y_pred)
            precision, recall, f1_score, _ = precision_recall_fscore_support(
                y_encoded, y_pred, average='weighted', zero_division=0
            )
            
            # Loss
            loss = self.model.evaluate(X, y_encoded, verbose=0)
            if isinstance(loss, list):
                loss = loss[0]  # Tomar solo el loss, no las métricas adicionales
            
            # Distribución de clases
            unique, counts = np.unique(y, return_counts=True)
            class_distribution = dict(zip(unique, counts))
            
            # Métricas específicas para AM
            am_metrics = self._calculate_am_metrics(y, y_pred, y_encoded)
            
            results = {
                'snr_level': snr_level,
                'accuracy': float(accuracy),
                'precision': float(precision),
                'recall': float(recall),
                'f1_score': float(f1_score),
                'loss': float(loss),
                'num_samples': len(X),
                'class_distribution': class_distribution,
                'am_accuracy': am_metrics['am_accuracy'],
                'am_precision': am_metrics['am_precision'],
                'am_recall': am_metrics['am_recall'],
                'am_f1_score': am_metrics['am_f1_score']
            }
            
            logger.info(f"SNR {snr_level} dB - Accuracy: {accuracy:.4f}, AM Accuracy: {am_metrics['am_accuracy']:.4f}")
            
            return results
            
        except Exception as e:
            logger.error(f"Error evaluando SNR {snr_level} dB: {e}")
            return {
                'snr_level': snr_level,
                'accuracy': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'f1_score': 0.0,
                'loss': float('inf'),
                'num_samples': 0,
                'class_distribution': {},
                'am_accuracy': 0.0,
                'am_precision': 0.0,
                'am_recall': 0.0,
                'am_f1_score': 0.0,
                'error': str(e)
            }
    
    def _calculate_am_metrics(self, y_true_labels, y_pred_indices, y_true_encoded):
        """Calcular métricas específicas para señales AM"""
        try:
            # Encontrar índice de clase AM
            am_class_name = 'AM_combined'
            if am_class_name in self.label_encoder.classes_:
                am_class_index = np.where(self.label_encoder.classes_ == am_class_name)[0][0]
                
                # Crear máscaras para AM
                am_mask_true = (y_true_encoded == am_class_index)
                am_mask_pred = (y_pred_indices == am_class_index)
                
                if np.any(am_mask_true):
                    # Métricas para AM
                    am_accuracy = np.mean(am_mask_true == am_mask_pred)
                    
                    # Precision, Recall, F1 para AM
                    am_precision = np.sum(am_mask_true & am_mask_pred) / (np.sum(am_mask_pred) + 1e-8)
                    am_recall = np.sum(am_mask_true & am_mask_pred) / (np.sum(am_mask_true) + 1e-8)
                    am_f1 = 2 * (am_precision * am_recall) / (am_precision + am_recall + 1e-8)
                    
                    return {
                        'am_accuracy': float(am_accuracy),
                        'am_precision': float(am_precision),
                        'am_recall': float(am_recall),
                        'am_f1_score': float(am_f1)
                    }
                else:
                    return {
                        'am_accuracy': 0.0,
                        'am_precision': 0.0,
                        'am_recall': 0.0,
                        'am_f1_score': 0.0
                    }
            else:
                return {
                    'am_accuracy': 0.0,
                    'am_precision': 0.0,
                    'am_recall': 0.0,
                    'am_f1_score': 0.0
                }
                
        except Exception as e:
            logger.warning(f"Error calculando métricas AM: {e}")
            return {
                'am_accuracy': 0.0,
                'am_precision': 0.0,
                'am_recall': 0.0,
                'am_f1_score': 0.0
            }
    
    def evaluate_all_snr_levels(self):
        """Evaluar todos los niveles SNR"""
        logger.info("Iniciando evaluación en todos los niveles SNR")
        
        results = []
        
        for snr_level in self.snr_levels:
            result = self.evaluate_snr_level(snr_level)
            results.append(result)
        
        # Guardar resultados
        self._save_results(results)
        
        # Generar visualizaciones
        self._create_visualizations(results)
        
        # Generar reporte
        self._generate_report(results)
        
        return results
    
    def _save_results(self, results):
        """Guardar resultados en CSV y JSON"""
        # DataFrame
        df = pd.DataFrame(results)
        csv_path = os.path.join(self.output_dir, 'snr_performance.csv')
        df.to_csv(csv_path, index=False)
        
        # Convertir a tipos serializables
        def make_serializable(obj):
            if isinstance(obj, dict):
                return {make_serializable(k): make_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [make_serializable(x) for x in obj]
            elif isinstance(obj, (np.integer, np.int64, np.int32)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float64, np.float32)):
                return float(obj)
            elif isinstance(obj, np.str_):
                return str(obj)
            else:
                return obj
        serializable_results = make_serializable(results)
        
        # JSON
        json_path = os.path.join(self.output_dir, 'snr_performance.json')
        with open(json_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        logger.info(f"Resultados guardados en: {csv_path}")
        logger.info(f"Resultados guardados en: {json_path}")
    
    def _create_visualizations(self, results):
        """Crear visualizaciones de rendimiento SNR"""
        # Filtrar resultados válidos
        valid_results = [r for r in results if 'error' not in r or r['error'] is None]
        
        if not valid_results:
            logger.warning("No hay resultados válidos para visualizar")
            return
        
        # Configurar estilo
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Datos para gráficos
        snr_levels = [r['snr_level'] for r in valid_results]
        accuracies = [r['accuracy'] for r in valid_results]
        am_accuracies = [r['am_accuracy'] for r in valid_results]
        losses = [r['loss'] for r in valid_results]
        num_samples = [r['num_samples'] for r in valid_results]
        
        # 1. SNR vs Accuracy
        axes[0, 0].plot(snr_levels, accuracies, 'o-', linewidth=2, markersize=8, label='General Accuracy')
        axes[0, 0].plot(snr_levels, am_accuracies, 's-', linewidth=2, markersize=8, label='AM Accuracy')
        axes[0, 0].set_xlabel('SNR (dB)')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_title('Rendimiento vs SNR')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. SNR vs Loss
        axes[0, 1].plot(snr_levels, losses, 'o-', linewidth=2, markersize=8, color='red')
        axes[0, 1].set_xlabel('SNR (dB)')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].set_title('Loss vs SNR')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. SNR vs Número de muestras
        axes[1, 0].bar(snr_levels, num_samples, alpha=0.7, color='green')
        axes[1, 0].set_xlabel('SNR (dB)')
        axes[1, 0].set_ylabel('Número de muestras')
        axes[1, 0].set_title('Distribución de muestras por SNR')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Comparación de métricas
        metrics = ['precision', 'recall', 'f1_score']
        colors = ['blue', 'green', 'orange']
        
        for i, metric in enumerate(metrics):
            values = [r[metric] for r in valid_results]
            axes[1, 1].plot(snr_levels, values, 'o-', linewidth=2, markersize=8, 
                           label=metric.replace('_', ' ').title(), color=colors[i])
        
        axes[1, 1].set_xlabel('SNR (dB)')
        axes[1, 1].set_ylabel('Score')
        axes[1, 1].set_title('Métricas de Clasificación vs SNR')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Guardar gráfico
        plot_path = os.path.join(self.output_dir, 'snr_vs_accuracy.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Visualizaciones guardadas en: {plot_path}")
    
    def _generate_report(self, results):
        """Generar reporte detallado"""
        # Filtrar resultados válidos
        valid_results = [r for r in results if 'error' not in r or r['error'] is None]
        
        if not valid_results:
            logger.warning("No hay resultados válidos para reporte")
            return
        
        # Encontrar mejor y peor SNR
        best_snr = max(valid_results, key=lambda x: x['accuracy'])
        worst_snr = min(valid_results, key=lambda x: x['accuracy'])
        
        # Calcular estadísticas
        accuracies = [r['accuracy'] for r in valid_results]
        am_accuracies = [r['am_accuracy'] for r in valid_results]
        
        report_path = os.path.join(self.output_dir, 'snr_summary.txt')
        with open(report_path, 'w') as f:
            f.write("REPORTE DE EVALUACIÓN SNR\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Modelo evaluado: {self.model_path}\n")
            f.write(f"Dataset: {self.dataset_path}\n")
            f.write(f"Niveles SNR evaluados: {len(valid_results)}\n\n")
            
            f.write("ESTADÍSTICAS GENERALES\n")
            f.write("-" * 30 + "\n")
            f.write(f"Accuracy promedio: {np.mean(accuracies):.4f}\n")
            f.write(f"Accuracy AM promedio: {np.mean(am_accuracies):.4f}\n")
            f.write(f"Accuracy máxima: {np.max(accuracies):.4f} (SNR: {best_snr['snr_level']} dB)\n")
            f.write(f"Accuracy mínima: {np.min(accuracies):.4f} (SNR: {worst_snr['snr_level']} dB)\n\n")
            
            f.write("MEJOR RENDIMIENTO\n")
            f.write("-" * 30 + "\n")
            f.write(f"SNR: {best_snr['snr_level']} dB\n")
            f.write(f"Accuracy: {best_snr['accuracy']:.4f}\n")
            f.write(f"AM Accuracy: {best_snr['am_accuracy']:.4f}\n")
            f.write(f"Precision: {best_snr['precision']:.4f}\n")
            f.write(f"Recall: {best_snr['recall']:.4f}\n")
            f.write(f"F1-Score: {best_snr['f1_score']:.4f}\n")
            f.write(f"Muestras: {best_snr['num_samples']}\n\n")
            
            f.write("PEOR RENDIMIENTO\n")
            f.write("-" * 30 + "\n")
            f.write(f"SNR: {worst_snr['snr_level']} dB\n")
            f.write(f"Accuracy: {worst_snr['accuracy']:.4f}\n")
            f.write(f"AM Accuracy: {worst_snr['am_accuracy']:.4f}\n")
            f.write(f"Precision: {worst_snr['precision']:.4f}\n")
            f.write(f"Recall: {worst_snr['recall']:.4f}\n")
            f.write(f"F1-Score: {worst_snr['f1_score']:.4f}\n")
            f.write(f"Muestras: {worst_snr['num_samples']}\n\n")
            
            f.write("RESULTADOS POR SNR\n")
            f.write("-" * 30 + "\n")
            for result in sorted(valid_results, key=lambda x: x['snr_level']):
                f.write(f"SNR {result['snr_level']:3d} dB: "
                       f"Acc={result['accuracy']:.4f}, "
                       f"AM_Acc={result['am_accuracy']:.4f}, "
                       f"F1={result['f1_score']:.4f}, "
                       f"Samples={result['num_samples']}\n")
        
        # Generar tabla LaTeX con TODOS los resultados (incluyendo SNR sin datos)
        self._generate_latex_table(results)
        
        logger.info(f"Reporte guardado en: {report_path}")
    
    def _generate_latex_table(self, results):
        """Generar tabla LaTeX para paper con TODOS los SNR de -20 a 18 dB"""
        latex_path = os.path.join(self.output_dir, 'latex_table.txt')
        
        # Crear diccionario para acceso rápido por SNR
        results_dict = {r['snr_level']: r for r in results}
        metric_keys = ['accuracy', 'am_accuracy', 'precision', 'recall', 'f1_score']
        
        with open(latex_path, 'w') as f:
            f.write("% Tabla LaTeX para paper - Rendimiento por SNR\n")
            f.write("\\begin{table}[h]\n")
            f.write("\\centering\n")
            f.write("\\caption{Rendimiento del modelo por nivel SNR}\n")
            f.write("\\label{tab:snr_performance}\n")
            f.write("\\begin{tabular}{|c|c|c|c|c|c|}\n")
            f.write("\\hline\n")
            f.write("SNR (dB) & Accuracy & AM Accuracy & Precision & Recall & F1-Score \\\\\n")
            f.write("\\hline\n")
            
            # Iterar por TODOS los SNR de -20 a 18 en pasos de 2
            for snr_level in range(-20, 20, 2):
                if snr_level in results_dict:
                    result = results_dict[snr_level]
                    # Usar 0.0 si falta alguna métrica
                    values = [result.get(k, 0.0) for k in metric_keys]
                    f.write(f"{snr_level:3d} & "
                           f"{values[0]:.4f} & "
                           f"{values[1]:.4f} & "
                           f"{values[2]:.4f} & "
                           f"{values[3]:.4f} & "
                           f"{values[4]:.4f} \\\\\n")
                else:
                    # SNR sin datos - mostrar 0.0
                    f.write(f"{snr_level:3d} & 0.0000 & 0.0000 & 0.0000 & 0.0000 & 0.0000 \\\\\n")
            
            f.write("\\hline\n")
            f.write("\\end{tabular}\n")
            f.write("\\end{table}\n")
        
        logger.info(f"Tabla LaTeX guardada en: {latex_path}")

def main():
    """Función principal"""
    # Configurar rutas
    model_path = "results/models/best_model.h5"
    dataset_path = "/Users/felixsuarez/Downloads/RadComOta2.45GHz.hdf5"
    output_dir = "results/snr_analysis"
    
    logger.info("Iniciando evaluación SNR del modelo...")
    
    # Verificar que el modelo existe
    if not os.path.exists(model_path):
        logger.error(f"Modelo no encontrado: {model_path}")
        return
    
    # Crear evaluador
    evaluator = SNREvaluator(model_path, dataset_path, output_dir)
    
    # Evaluar todos los niveles SNR
    results = evaluator.evaluate_all_snr_levels()
    
    logger.info("Evaluación SNR completada exitosamente")
    logger.info(f"Resultados guardados en: {output_dir}")

if __name__ == "__main__":
    main() 