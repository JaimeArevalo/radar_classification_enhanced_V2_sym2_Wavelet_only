#!/usr/bin/env python3
"""
Script para investigar el patrón real de SNR en el dataset
"""

import h5py
import ast
import logging
from collections import defaultdict

# Configurar logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def investigate_snr_pattern(dataset_path):
    """Investigar el patrón real de SNR en el dataset"""
    
    logger.info(f"Investigando patrón SNR en: {dataset_path}")
    
    try:
        with h5py.File(dataset_path, 'r') as f:
            all_keys = list(f.keys())
            logger.info(f"Total de keys: {len(all_keys)}")
            
            # Analizar más keys para encontrar patrones
            logger.info("Analizando patrones en las primeras 1000 keys...")
            
            # Contadores
            modulation_counts = defaultdict(int)
            signal_type_counts = defaultdict(int)
            param_counts = defaultdict(int)
            snr_counts = defaultdict(int)
            
            # Analizar estructura completa
            for i, key in enumerate(all_keys[:1000]):
                try:
                    parsed = ast.literal_eval(key)
                    if isinstance(parsed, tuple) and len(parsed) >= 4:
                        modulation = parsed[0]
                        signal_type = parsed[1]
                        param = parsed[2]
                        snr = parsed[3]
                        
                        modulation_counts[modulation] += 1
                        signal_type_counts[signal_type] += 1
                        param_counts[param] += 1
                        snr_counts[snr] += 1
                        
                        # Log algunos ejemplos
                        if i < 20:
                            logger.info(f"  {i}: {parsed}")
                            
                except Exception as e:
                    logger.warning(f"Error parseando key {i}: {e}")
            
            logger.info("\n=== ANÁLISIS DE PATRONES ===")
            
            logger.info("\nModulaciones encontradas:")
            for mod, count in sorted(modulation_counts.items()):
                logger.info(f"  {mod}: {count}")
            
            logger.info("\nTipos de señal encontrados:")
            for sig_type, count in sorted(signal_type_counts.items()):
                logger.info(f"  {sig_type}: {count}")
            
            logger.info("\nParámetros encontrados:")
            for param, count in sorted(param_counts.items()):
                logger.info(f"  {param}: {count}")
            
            logger.info("\nValores SNR encontrados (primeros 50):")
            snr_sorted = sorted(snr_counts.keys(), key=lambda x: int(x) if x.isdigit() else 0)
            for snr in snr_sorted[:50]:
                logger.info(f"  {snr}: {snr_counts[snr]}")
            
            # Buscar patrones cíclicos en SNR
            logger.info("\n=== BÚSQUEDA DE PATRÓN CÍCLICO SNR ===")
            
            # Convertir a enteros y buscar patrones
            snr_ints = []
            for snr in snr_counts.keys():
                try:
                    snr_ints.append(int(snr))
                except ValueError:
                    continue
            
            snr_ints.sort()
            logger.info(f"SNR como enteros (primeros 50): {snr_ints[:50]}")
            
            # Buscar si hay un patrón cíclico
            if len(snr_ints) >= 20:
                # Verificar si hay un patrón de 20 elementos
                first_20 = snr_ints[:20]
                logger.info(f"Primeros 20 SNR: {first_20}")
                
                # Verificar si hay un patrón de incremento de 2
                differences = [snr_ints[i+1] - snr_ints[i] for i in range(len(snr_ints)-1)]
                logger.info(f"Diferencias entre SNR consecutivos (primeros 20): {differences[:20]}")
                
                # Buscar el patrón más común
                from collections import Counter
                diff_counter = Counter(differences)
                logger.info(f"Diferencias más comunes: {diff_counter.most_common(10)}")
            
            # Buscar en todo el dataset para encontrar el patrón real
            logger.info("\n=== BÚSQUEDA EN TODO EL DATASET ===")
            
            # Tomar una muestra más grande
            sample_size = min(10000, len(all_keys))
            sample_keys = all_keys[:sample_size]
            
            all_snr_values = set()
            for key in sample_keys:
                try:
                    parsed = ast.literal_eval(key)
                    if isinstance(parsed, tuple) and len(parsed) >= 4:
                        all_snr_values.add(parsed[3])
                except:
                    continue
            
            logger.info(f"Valores SNR únicos encontrados en muestra de {sample_size}: {len(all_snr_values)}")
            
            # Convertir a enteros y ordenar
            snr_int_values = []
            for snr in all_snr_values:
                try:
                    snr_int_values.append(int(snr))
                except ValueError:
                    continue
            
            snr_int_values.sort()
            logger.info(f"Rango de SNR: {min(snr_int_values)} a {max(snr_int_values)}")
            
            # Buscar si hay un patrón cíclico de 20
            if len(snr_int_values) >= 20:
                # Verificar si los primeros 20 siguen el patrón -20, -18, -16, ..., 18
                expected_pattern = list(range(-20, 20, 2))
                first_20_actual = snr_int_values[:20]
                
                logger.info(f"Patrón esperado: {expected_pattern}")
                logger.info(f"Primeros 20 reales: {first_20_actual}")
                
                if first_20_actual == expected_pattern:
                    logger.info("✅ ¡PATRÓN CÍCLICO ENCONTRADO! Los primeros 20 SNR siguen el patrón esperado.")
                else:
                    logger.info("❌ No se encontró el patrón cíclico esperado en los primeros 20.")
                    
                    # Buscar si el patrón está en otro lugar
                    for i in range(len(snr_int_values) - 20):
                        window = snr_int_values[i:i+20]
                        if window == expected_pattern:
                            logger.info(f"✅ Patrón encontrado en posición {i}: {window}")
                            break
                    else:
                        logger.info("❌ Patrón cíclico no encontrado en ninguna posición.")
            
    except Exception as e:
        logger.error(f"Error investigando dataset: {e}")

def main():
    dataset_path = "/Users/felixsuarez/Downloads/RadComOta2.45GHz.hdf5"
    investigate_snr_pattern(dataset_path)

if __name__ == "__main__":
    main() 