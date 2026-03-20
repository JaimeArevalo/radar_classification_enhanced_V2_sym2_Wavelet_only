#!/usr/bin/env python3
"""
Script de diagnóstico para entender la estructura real de las keys del dataset
"""

import h5py
import ast
import logging

# Configurar logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def debug_dataset_structure(dataset_path):
    """Analizar la estructura real de las keys del dataset"""
    
    logger.info(f"Analizando estructura del dataset: {dataset_path}")
    
    try:
        with h5py.File(dataset_path, 'r') as f:
            all_keys = list(f.keys())
            logger.info(f"Total de keys: {len(all_keys)}")
            
            # Analizar las primeras 10 keys
            logger.info("Primeras 10 keys:")
            for i, key in enumerate(all_keys[:10]):
                logger.info(f"  {i}: {key} (tipo: {type(key)})")
                
                # Intentar parsear como tupla
                try:
                    if isinstance(key, str):
                        parsed = ast.literal_eval(key)
                        logger.info(f"    Parseado como: {parsed} (tipo: {type(parsed)})")
                        if isinstance(parsed, tuple):
                            logger.info(f"    Longitud: {len(parsed)}")
                            for j, elem in enumerate(parsed):
                                logger.info(f"    Elemento {j}: {elem} (tipo: {type(elem)})")
                except Exception as e:
                    logger.info(f"    Error parseando: {e}")
            
            # Buscar patrones en las keys
            logger.info("\nAnalizando patrones en las keys...")
            
            # Contar tipos de keys
            str_keys = [k for k in all_keys if isinstance(k, str)]
            tuple_keys = [k for k in all_keys if isinstance(k, tuple)]
            
            logger.info(f"Keys como string: {len(str_keys)}")
            logger.info(f"Keys como tupla: {len(tuple_keys)}")
            
            # Analizar estructura de strings que parecen tuplas
            tuple_like_strings = [k for k in str_keys if '(' in k and ')' in k]
            logger.info(f"Strings que parecen tuplas: {len(tuple_like_strings)}")
            
            if tuple_like_strings:
                logger.info("Ejemplos de strings que parecen tuplas:")
                for i, key in enumerate(tuple_like_strings[:5]):
                    logger.info(f"  {i}: {key}")
                    try:
                        parsed = ast.literal_eval(key)
                        logger.info(f"    Parseado: {parsed}")
                    except Exception as e:
                        logger.info(f"    Error: {e}")
            
            # Buscar patrones de SNR
            logger.info("\nBuscando patrones de SNR...")
            snr_patterns = {}
            
            for key in all_keys[:100]:  # Analizar solo las primeras 100
                try:
                    if isinstance(key, str):
                        parsed = ast.literal_eval(key)
                    else:
                        parsed = key
                    
                    if isinstance(parsed, tuple) and len(parsed) >= 4:
                        snr_index = parsed[3]
                        if snr_index not in snr_patterns:
                            snr_patterns[snr_index] = 0
                        snr_patterns[snr_index] += 1
                        
                except Exception:
                    continue
            
            logger.info("Patrones de SNR encontrados:")
            for snr_index, count in sorted(snr_patterns.items()):
                logger.info(f"  SNR índice {snr_index}: {count} ocurrencias")
            
    except Exception as e:
        logger.error(f"Error analizando dataset: {e}")

def main():
    dataset_path = "/Users/felixsuarez/Downloads/RadComOta2.45GHz.hdf5"
    debug_dataset_structure(dataset_path)

if __name__ == "__main__":
    main() 