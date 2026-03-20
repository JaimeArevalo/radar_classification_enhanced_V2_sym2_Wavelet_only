#!/usr/bin/env python3
"""
Script para encontrar el mapeo correcto de valores SNR
"""

import h5py
import ast
import logging
import numpy as np
from collections import defaultdict

# Configurar logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def find_snr_mapping(dataset_path):
    """Encontrar el mapeo correcto de valores SNR"""
    
    logger.info(f"Buscando mapeo SNR en: {dataset_path}")
    
    try:
        with h5py.File(dataset_path, 'r') as f:
            all_keys = list(f.keys())
            logger.info(f"Total de keys: {len(all_keys)}")
            
            # Analizar una muestra más grande para entender la distribución
            sample_size = min(50000, len(all_keys))
            sample_keys = all_keys[:sample_size]
            
            # Recolectar todos los valores SNR únicos
            snr_values = set()
            modulation_snr_map = defaultdict(set)
            
            for key in sample_keys:
                try:
                    parsed = ast.literal_eval(key)
                    if isinstance(parsed, tuple) and len(parsed) >= 4:
                        modulation = parsed[0]
                        snr = parsed[3]
                        snr_values.add(snr)
                        modulation_snr_map[modulation].add(snr)
                except:
                    continue
            
            logger.info(f"Valores SNR únicos encontrados: {len(snr_values)}")
            logger.info(f"Rango de SNR: {min(snr_values)} a {max(snr_values)}")
            
            # Convertir a enteros y ordenar
            snr_ints = []
            for snr in snr_values:
                try:
                    snr_ints.append(int(snr))
                except ValueError:
                    continue
            
            snr_ints.sort()
            logger.info(f"SNR como enteros ordenados (primeros 50): {snr_ints[:50]}")
            logger.info(f"SNR como enteros ordenados (últimos 50): {snr_ints[-50:]}")
            
            # Buscar patrones en la distribución
            logger.info("\n=== ANÁLISIS DE DISTRIBUCIÓN ===")
            
            # Verificar si hay un patrón de 20 valores
            if len(snr_ints) >= 20:
                # Buscar si hay grupos de 20 valores consecutivos
                for i in range(0, len(snr_ints) - 19, 20):
                    group = snr_ints[i:i+20]
                    logger.info(f"Grupo {i//20}: {group}")
                    
                    # Verificar si este grupo podría ser un patrón cíclico
                    if len(group) == 20:
                        # Calcular diferencias
                        differences = [group[j+1] - group[j] for j in range(len(group)-1)]
                        logger.info(f"  Diferencias: {differences}")
                        
                        # Verificar si las diferencias son consistentes
                        if len(set(differences)) == 1:
                            logger.info(f"  ✅ Patrón consistente encontrado con diferencia: {differences[0]}")
                        else:
                            logger.info(f"  ❌ No es un patrón consistente")
            
            # Buscar si hay un patrón de mapeo lineal
            logger.info("\n=== BÚSQUEDA DE MAPEO LINEAL ===")
            
            # Asumir que los valores van de 0 a 6999 y mapear a -20 a 18 dB
            if len(snr_ints) > 0:
                min_snr = min(snr_ints)
                max_snr = max(snr_ints)
                
                # Crear mapeo lineal
                def linear_mapping(snr_index):
                    """Mapeo lineal de índice a SNR dB"""
                    if max_snr == min_snr:
                        return 0
                    # Mapear de [min_snr, max_snr] a [-20, 18]
                    normalized = (snr_index - min_snr) / (max_snr - min_snr)
                    return -20 + normalized * 38  # 38 = 18 - (-20)
                
                logger.info(f"Mapeo lineal: [{min_snr}, {max_snr}] -> [-20, 18] dB")
                
                # Probar algunos valores
                test_values = [min_snr, min_snr + (max_snr - min_snr)//4, min_snr + (max_snr - min_snr)//2, 
                              min_snr + 3*(max_snr - min_snr)//4, max_snr]
                
                logger.info("Ejemplos de mapeo:")
                for val in test_values:
                    snr_dB = linear_mapping(val)
                    logger.info(f"  {val} -> {snr_dB:.2f} dB")
                
                # Buscar si hay un patrón de 20 valores que se repite
                logger.info("\n=== BÚSQUEDA DE PATRÓN REPETITIVO ===")
                
                # Buscar si los primeros 20 valores se repiten
                if len(snr_ints) >= 40:
                    first_20 = snr_ints[:20]
                    second_20 = snr_ints[20:40]
                    
                    logger.info(f"Primeros 20: {first_20}")
                    logger.info(f"Segundos 20: {second_20}")
                    
                    if first_20 == second_20:
                        logger.info("✅ ¡PATRÓN REPETITIVO ENCONTRADO! Los primeros 20 valores se repiten.")
                        
                        # Crear mapeo cíclico basado en estos 20 valores
                        cyclic_mapping = {}
                        for i, snr_index in enumerate(first_20):
                            snr_dB = -20 + i * 2  # Mapeo cíclico estándar
                            cyclic_mapping[snr_index] = snr_dB
                        
                        logger.info("Mapeo cíclico creado:")
                        for snr_index, snr_dB in cyclic_mapping.items():
                            logger.info(f"  {snr_index} -> {snr_dB} dB")
                        
                        return cyclic_mapping
                    else:
                        logger.info("❌ No se encontró patrón repetitivo en los primeros 40 valores.")
                
                # Si no hay patrón cíclico, usar mapeo lineal
                logger.info("Usando mapeo lineal como fallback...")
                return linear_mapping
            
    except Exception as e:
        logger.error(f"Error buscando mapeo SNR: {e}")
        return None

def test_snr_mapping(mapping_func, dataset_path):
    """Probar el mapeo SNR encontrado"""
    
    logger.info("Probando mapeo SNR...")
    
    try:
        with h5py.File(dataset_path, 'r') as f:
            all_keys = list(f.keys())
            
            # Probar con algunas keys
            test_keys = all_keys[:100]
            
            snr_dB_values = []
            for key in test_keys:
                try:
                    parsed = ast.literal_eval(key)
                    if isinstance(parsed, tuple) and len(parsed) >= 4:
                        snr_index = int(parsed[3])
                        if callable(mapping_func):
                            snr_dB = mapping_func(snr_index)
                        else:
                            snr_dB = mapping_func.get(snr_index, 0)
                        snr_dB_values.append(snr_dB)
                except:
                    continue
            
            if snr_dB_values:
                logger.info(f"Rango de SNR dB: {min(snr_dB_values):.2f} a {max(snr_dB_values):.2f}")
                logger.info(f"Distribución de SNR dB: {np.histogram(snr_dB_values, bins=10)}")
                
                # Verificar si los valores están en el rango esperado
                in_range = sum(1 for x in snr_dB_values if -20 <= x <= 18)
                logger.info(f"Valores en rango [-20, 18] dB: {in_range}/{len(snr_dB_values)} ({in_range/len(snr_dB_values)*100:.1f}%)")
    
    except Exception as e:
        logger.error(f"Error probando mapeo: {e}")

def main():
    dataset_path = "/Users/felixsuarez/Downloads/RadComOta2.45GHz.hdf5"
    
    # Encontrar mapeo
    mapping = find_snr_mapping(dataset_path)
    
    if mapping:
        logger.info("✅ Mapeo SNR encontrado")
        test_snr_mapping(mapping, dataset_path)
    else:
        logger.error("❌ No se pudo encontrar mapeo SNR")

if __name__ == "__main__":
    main() 