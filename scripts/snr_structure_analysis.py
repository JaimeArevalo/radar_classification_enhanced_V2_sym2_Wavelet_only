#!/usr/bin/env python3
"""
Análisis de estructura SNR del dataset HDF5
Extrae metadatos de SNR sin procesar señales completas
"""

import h5py
import numpy as np
import ast
import logging
from collections import defaultdict
import os
import json

# Configurar logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_snr_mapping():
    """
    Crear mapeo lineal de índices SNR a valores dB
    Mapeo: snr_dB = -20 + (snr_index / 6999) * 38
    Rango: -20 a 18 dB
    """
    def linear_mapping(snr_index):
        """Mapeo lineal de índice a SNR dB"""
        if snr_index < 0 or snr_index > 6999:
            return 0
        # Mapear de [0, 6999] a [-20, 18]
        normalized = snr_index / 6999
        return -20 + normalized * 38  # 38 = 18 - (-20)
    
    return linear_mapping

def extract_snr_from_key(key):
    """
    Extraer SNR de una key del dataset
    
    Args:
        key: String que representa una tupla
        
    Returns:
        tuple: (snr_index, snr_dB) o None si no se puede parsear
    """
    try:
        # Parsear string como tupla
        if isinstance(key, str):
            key_tuple = ast.literal_eval(key)
        else:
            key_tuple = key
            
        # El 4º elemento (índice 3) es el SNR_INDEX
        if len(key_tuple) >= 4:
            snr_index = int(key_tuple[3])
            snr_mapping = create_snr_mapping()
            snr_dB = snr_mapping(snr_index)
            return snr_index, snr_dB
        else:
            return None, None
            
    except Exception as e:
        logger.warning(f"No se pudo parsear key: {key}, error: {e}")
        return None, None

def analyze_snr_structure(dataset_path):
    """
    Analizar estructura SNR del dataset HDF5
    
    Args:
        dataset_path (str): Ruta al archivo HDF5
    """
    logger.info(f"Analizando estructura SNR de: {dataset_path}")
    
    if not os.path.exists(dataset_path):
        logger.error(f"Dataset no encontrado: {dataset_path}")
        return None
    
    # Crear mapeo SNR
    snr_mapping = create_snr_mapping()
    
    # Contadores para análisis
    total_keys = 0
    parsed_keys = 0
    snr_stats = defaultdict(int)
    modulation_stats = defaultdict(int)
    signal_type_stats = defaultdict(int)
    
    # Análisis por SNR
    snr_levels = defaultdict(int)
    snr_modulation_dist = defaultdict(lambda: defaultdict(int))
    
    try:
        with h5py.File(dataset_path, 'r') as f:
            all_keys = list(f.keys())
            total_keys = len(all_keys)
            logger.info(f"Total de keys en el dataset: {total_keys}")
            
            # Analizar cada key
            for key in all_keys:
                snr_index, snr_dB = extract_snr_from_key(key)
                
                if snr_index is not None and snr_dB is not None:
                    parsed_keys += 1
                    snr_stats[snr_index] += 1
                    snr_levels[snr_dB] += 1
                    
                    # Extraer modulación y tipo de señal
                    try:
                        if isinstance(key, str):
                            key_tuple = ast.literal_eval(key)
                        else:
                            key_tuple = key
                            
                        modulation = key_tuple[0]
                        signal_type = key_tuple[1]
                        
                        modulation_stats[modulation] += 1
                        signal_type_stats[signal_type] += 1
                        snr_modulation_dist[snr_dB][modulation] += 1
                        
                    except Exception as e:
                        logger.warning(f"Error extrayendo modulación de key: {key}")
                
            logger.info(f"Keys parseadas exitosamente: {parsed_keys}/{total_keys}")
            
            # Generar reporte
            report = {
                'dataset_path': dataset_path,
                'total_keys': total_keys,
                'parsed_keys': parsed_keys,
                'parse_rate': parsed_keys / total_keys if total_keys > 0 else 0,
                'snr_mapping_info': {
                    'type': 'linear',
                    'range': [0, 6999],
                    'output_range': [-20, 18],
                    'formula': 'snr_dB = -20 + (snr_index / 6999) * 38'
                },
                'snr_stats': dict(snr_stats),
                'snr_levels': dict(snr_levels),
                'modulation_stats': dict(modulation_stats),
                'signal_type_stats': dict(signal_type_stats),
                'snr_modulation_distribution': {
                    str(snr): dict(mod_dist) 
                    for snr, mod_dist in snr_modulation_dist.items()
                }
            }
            
            return report
            
    except Exception as e:
        logger.error(f"Error analizando dataset: {e}")
        return None

def save_snr_summary(report, output_dir):
    """
    Guardar reporte de análisis SNR
    
    Args:
        report (dict): Reporte de análisis
        output_dir (str): Directorio de salida
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Guardar JSON completo
    json_path = os.path.join(output_dir, 'snr_analysis.json')
    with open(json_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    # Generar reporte de texto
    txt_path = os.path.join(output_dir, 'snr_summary.txt')
    with open(txt_path, 'w') as f:
        f.write("ANÁLISIS DE ESTRUCTURA SNR\n")
        f.write("=" * 50 + "\n\n")
        
        f.write(f"Dataset: {report['dataset_path']}\n")
        f.write(f"Total de keys: {report['total_keys']}\n")
        f.write(f"Keys parseadas: {report['parsed_keys']}\n")
        f.write(f"Tasa de parseo: {report['parse_rate']:.2%}\n\n")
        
        f.write("Mapeo SNR (índice -> dB):\n")
        f.write("-" * 30 + "\n")
        mapping_info = report['snr_mapping_info']
        f.write(f"  Tipo: {mapping_info['type']}\n")
        f.write(f"  Rango de entrada: {mapping_info['range']}\n")
        f.write(f"  Rango de salida: {mapping_info['output_range']} dB\n")
        f.write(f"  Fórmula: {mapping_info['formula']}\n\n")
        
        f.write("Distribución por niveles SNR:\n")
        f.write("-" * 30 + "\n")
        for snr in sorted(report['snr_levels'].keys()):
            f.write(f"  {snr} dB: {report['snr_levels'][snr]} muestras\n")
        
        f.write("\nEstadísticas por modulación:\n")
        f.write("-" * 30 + "\n")
        for mod, count in sorted(report['modulation_stats'].items()):
            f.write(f"  {mod}: {count} muestras\n")
    
    logger.info(f"Reporte guardado en: {output_dir}")
    return txt_path

def main():
    """Función principal"""
    # Configurar rutas
    dataset_path = "/Users/felixsuarez/Downloads/RadComOta2.45GHz.hdf5"
    output_dir = "results/snr_analysis"
    
    logger.info("Iniciando análisis de estructura SNR...")
    
    # Analizar estructura SNR
    report = analyze_snr_structure(dataset_path)
    
    if report:
        # Guardar reporte
        summary_path = save_snr_summary(report, output_dir)
        
        # Mostrar resumen
        logger.info("=== RESUMEN DEL ANÁLISIS SNR ===")
        logger.info(f"Dataset: {report['dataset_path']}")
        logger.info(f"Total keys: {report['total_keys']}")
        logger.info(f"Keys parseadas: {report['parsed_keys']}")
        logger.info(f"Tasa de parseo: {report['parse_rate']:.2%}")
        
        # Mostrar niveles SNR disponibles
        available_snrs = sorted(report['snr_levels'].keys())
        logger.info(f"Niveles SNR disponibles: {available_snrs}")
        
        # Mostrar distribución de modulaciones
        logger.info("Distribución por modulación:")
        for mod, count in sorted(report['modulation_stats'].items()):
            logger.info(f"  {mod}: {count} muestras")
        
        logger.info(f"Reporte completo guardado en: {summary_path}")
        
    else:
        logger.error("No se pudo completar el análisis SNR")

if __name__ == "__main__":
    main() 