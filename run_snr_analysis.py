#!/usr/bin/env python3
"""
Pipeline principal para análisis SNR
Automatiza todo el proceso de análisis de rendimiento por SNR
"""

import os
import sys
import subprocess
import logging
import time
from pathlib import Path

# Configurar logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_command(command, description):
    """
    Ejecutar comando y manejar errores
    
    Args:
        command (str): Comando a ejecutar
        description (str): Descripción del comando
    """
    logger.info(f"Ejecutando: {description}")
    logger.info(f"Comando: {command}")
    
    try:
        result = subprocess.run(command, shell=True, check=True, 
                              capture_output=True, text=True)
        logger.info(f"✅ {description} completado exitosamente")
        if result.stdout:
            logger.info(f"Salida: {result.stdout}")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"❌ Error en {description}: {e}")
        logger.error(f"Error output: {e.stderr}")
        return False

def check_output_files():
    """Verificar que todos los archivos de output fueron creados"""
    logger.info("Verificando archivos de output...")
    
    output_dir = "results/snr_analysis"
    required_files = [
        "snr_analysis.json",
        "snr_summary.txt", 
        "snr_performance.csv",
        "snr_performance.json",
        "snr_vs_accuracy.png",
        "latex_table.txt"
    ]
    
    missing_files = []
    for file in required_files:
        file_path = os.path.join(output_dir, file)
        if not os.path.exists(file_path):
            missing_files.append(file)
        else:
            file_size = os.path.getsize(file_path)
            logger.info(f"✅ {file}: {file_size} bytes")
    
    if missing_files:
        logger.warning(f"Archivos faltantes: {missing_files}")
        return False
    else:
        logger.info("✅ Todos los archivos de output fueron creados")
        return True

def print_summary():
    """Imprimir resumen del análisis"""
    logger.info("=" * 60)
    logger.info("🎉 ANÁLISIS SNR COMPLETADO EXITOSAMENTE")
    logger.info("=" * 60)
    
    # Leer resultados principales
    try:
        import json
        with open("results/snr_analysis/snr_performance.json", 'r') as f:
            results = json.load(f)
        
        # Filtrar resultados válidos
        valid_results = [r for r in results if 'error' not in r or r['error'] is None]
        
        if valid_results:
            accuracies = [r['accuracy'] for r in valid_results]
            am_accuracies = [r['am_accuracy'] for r in valid_results]
            
            logger.info(f"📊 RESULTADOS PRINCIPALES:")
            logger.info(f"   • Niveles SNR evaluados: {len(valid_results)}")
            logger.info(f"   • Accuracy promedio: {sum(accuracies)/len(accuracies):.4f}")
            logger.info(f"   • AM Accuracy promedio: {sum(am_accuracies)/len(am_accuracies):.4f}")
            logger.info(f"   • Mejor SNR: {max(valid_results, key=lambda x: x['accuracy'])['snr_level']} dB")
            logger.info(f"   • Peor SNR: {min(valid_results, key=lambda x: x['accuracy'])['snr_level']} dB")
        
        logger.info(f"📁 ARCHIVOS GENERADOS:")
        logger.info(f"   • results/snr_analysis/snr_performance.csv")
        logger.info(f"   • results/snr_analysis/snr_performance.json")
        logger.info(f"   • results/snr_analysis/snr_vs_accuracy.png")
        logger.info(f"   • results/snr_analysis/snr_summary.txt")
        logger.info(f"   • results/snr_analysis/latex_table.txt")
        
        logger.info(f"📈 GRÁFICOS:")
        logger.info(f"   • SNR vs Accuracy (general y AM)")
        logger.info(f"   • SNR vs Loss")
        logger.info(f"   • Distribución de muestras por SNR")
        logger.info(f"   • Métricas de clasificación vs SNR")
        
        logger.info(f"📄 REPORTES:")
        logger.info(f"   • Análisis detallado en snr_summary.txt")
        logger.info(f"   • Tabla LaTeX lista para paper")
        logger.info(f"   • Datos estructurados en JSON/CSV")
        
    except Exception as e:
        logger.error(f"Error leyendo resultados: {e}")

def main():
    """Función principal del pipeline"""
    start_time = time.time()
    
    logger.info("🚀 INICIANDO PIPELINE DE ANÁLISIS SNR")
    logger.info("=" * 60)
    
    # STEP 1: Análisis de estructura SNR
    logger.info("📋 PASO 1: Análisis de estructura SNR")
    success = run_command(
        "python scripts/snr_structure_analysis.py",
        "Análisis de estructura SNR del dataset"
    )
    
    if not success:
        logger.error("❌ Falló el análisis de estructura SNR")
        return
    
    # STEP 2: Evaluación de modelo por SNR
    logger.info("📋 PASO 2: Evaluación de modelo por SNR")
    success = run_command(
        "python scripts/evaluate_model_snr.py",
        "Evaluación del modelo en diferentes niveles SNR"
    )
    
    if not success:
        logger.error("❌ Falló la evaluación SNR del modelo")
        return
    
    # STEP 3: Verificación de outputs
    logger.info("📋 PASO 3: Verificación de archivos de output")
    if not check_output_files():
        logger.error("❌ Faltan archivos de output")
        return
    
    # STEP 4: Reporte final
    logger.info("📋 PASO 4: Generando reporte final")
    print_summary()
    
    # Tiempo total
    total_time = time.time() - start_time
    logger.info(f"⏱️  Tiempo total de ejecución: {total_time:.2f} segundos")
    
    logger.info("🎯 PIPELINE COMPLETADO EXITOSAMENTE")
    logger.info("=" * 60)

if __name__ == "__main__":
    main() 