import h5py
import numpy as np
import logging
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import scipy.signal
import pywt
import ast
from collections import defaultdict

class DataLoader:
    def __init__(self, train_dataset_path, test_dataset_path=None, data_percentage=1.0, 
                 stratified=True, samples_per_class=25, combine_am=True, random_state=42):
        """
        Initialize DataLoader with separate train and test datasets
        
        Args:
            train_dataset_path (str): Path to training HDF5 dataset
            test_dataset_path (str): Path to testing HDF5 dataset (if None, will split train_dataset)
            data_percentage (float): Percentage of data to use (0.0 to 1.0)
            stratified (bool): Whether to use stratified sampling
            samples_per_class (int): Number of samples per class to select
            combine_am (bool): Whether to combine AM-related modulations (AM-DSB, AM-SSB, ASK) into one class
            random_state (int): Random seed for reproducibility
        """
        self.train_dataset_path = train_dataset_path
        self.test_dataset_path = test_dataset_path
        self.data_percentage = data_percentage
        self.stratified = stratified
        self.samples_per_class = samples_per_class
        self.combine_am = combine_am
        self.random_state = random_state
        
        # Initialize data containers
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.y_train_encoded = None
        self.y_test_encoded = None
        self.class_names = None
        self.label_encoder = LabelEncoder()
        
        # SNR mapping
        self.snr_mapping = self._create_snr_mapping()
        
        # Configure logging
        self.logger = logging.getLogger('src.data_loader')
        
    def _group_modulations(self, labels):
        """
        Group AM signals if combine_am is True
        
        Args:
            labels (numpy.ndarray): Original labels
            
        Returns:
            numpy.ndarray: Modified labels with grouped AM signals
        """
        if not self.combine_am:
            return labels
            
        # Create a copy of labels to modify
        new_labels = labels.copy()
        
        # Define AM-related signal types
        am_types = ['AM-DSB', 'AM-SSB', 'ASK']
        
        # Identify AM-related indices
        for i, label in enumerate(new_labels):
            for am_type in am_types:
                if am_type in label:
                    new_labels[i] = 'AM_combined'
                    break
        
        return new_labels
    
    def _create_snr_mapping(self):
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
    
    def _extract_snr_from_key(self, key):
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
                snr_dB = self.snr_mapping(snr_index)
                return snr_index, snr_dB
            else:
                return None, None
                
        except Exception as e:
            self.logger.warning(f"No se pudo parsear key: {key}, error: {e}")
            return None, None
    
    def get_available_snr_levels(self):
        """
        Obtener lista de niveles SNR (dB) realmente presentes en el dataset, redondeados a múltiplos de 2 dB en el rango -20 a 18.
        Returns:
            list: Lista de niveles SNR disponibles (int)
        """
        available_snrs = set()
        try:
            with h5py.File(self.train_dataset_path, 'r') as f:
                all_keys = list(f.keys())
                for key in all_keys:
                    snr_index, snr_dB = self._extract_snr_from_key(key)
                    if snr_dB is not None:
                        # Redondear a múltiplo de 2 más cercano
                        snr_rounded = int(round(snr_dB / 2) * 2)
                        if -20 <= snr_rounded <= 18:
                            available_snrs.add(snr_rounded)
        except Exception as e:
            self.logger.error(f"Error obteniendo niveles SNR: {e}")
        return sorted(list(available_snrs))
    
    def _process_signal(self, signal):
        """
        Process a single signal with only Sym2 wavelet features.
        
        Args:
            signal (numpy.ndarray): Raw signal data
        
        Returns:
            numpy.ndarray: Wavelet feature vector (sym2 only)
        """
        # Ensure signal is a numpy array
        if np.isscalar(signal):
            signal = np.array([signal])
        
        # Normalize signal
        signal = (signal - np.mean(signal)) / (np.std(signal) + 1e-8)
        
        # Wavelet features (Sym2, level 3)
        coeffs = pywt.wavedec(signal.squeeze(), 'sym2', level=3)
        wavelet_feats = np.concatenate([c.flatten() for c in coeffs])
        
        return wavelet_feats

    def _load_from_hdf5(self, file_path):
        """
        Load data from an HDF5 file
        
        Args:
            file_path (str): Path to HDF5 file
            
        Returns:
            tuple: (X, y) - Features and labels
        """
        self.logger.info(f"Loading data from {file_path}")
        
        try:
            with h5py.File(file_path, 'r') as f:
                # Get all keys
                all_keys = list(f.keys())
                self.logger.info(f"Total keys in the HDF5 file: {len(all_keys)}")
                
                # Group keys by signal type
                class_map = {}
                for k in all_keys:
                    # Extract signal type from key
                    if isinstance(k, tuple) or (isinstance(k, str) and ('(' in k)):
                        # Convert string tuple to actual tuple if necessary
                        if isinstance(k, str):
                            import ast
                            try:
                                k_tuple = ast.literal_eval(k)
                            except:
                                self.logger.warning(f"Could not parse key: {k}")
                                continue
                        else:
                            k_tuple = k
                        signal_type = f"{k_tuple[0]}_{k_tuple[1]}"
                    else:
                        signal_type = k
                        
                    if signal_type not in class_map:
                        class_map[signal_type] = []
                        
                    class_map[signal_type].append(k)
                
                # Select samples per class
                X_selected = []
                y_selected = []
                
                for signal_type, key_list in class_map.items():
                    # Select up to samples_per_class samples per class
                    if len(key_list) > 0:
                        # Use deterministic random selection
                        np.random.seed(self.random_state)
                        selected_keys = np.random.choice(
                            key_list, 
                            size=min(len(key_list), self.samples_per_class), 
                            replace=False
                        )
                        
                        for k in selected_keys:
                            signal = f[k][()]
                            processed_signal = self._process_signal(signal)
                            X_selected.append(processed_signal)
                            y_selected.append(signal_type)
                
                X = np.array(X_selected)
                y = np.array(y_selected)
                
                # Group AM signals if requested
                y = self._group_modulations(y)
                
                # Log class distribution
                unique, counts = np.unique(y, return_counts=True)
                self.logger.info(f"Class distribution: {dict(zip(unique, counts))}")
                
                return X, y
                
        except Exception as e:
            self.logger.error(f"Error loading dataset: {str(e)}")
            raise
    
    def load_data(self):
        """
        Load and preprocess data from HDF5 files
        
        Returns:
            tuple: (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        # Load training data
        X, y = self._load_from_hdf5(self.train_dataset_path)
        
        # Save class names
        self.class_names = np.unique(y)
        
        # First split: 70% train, 30% temp
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, 
            test_size=0.3,  # 30% for temp
            random_state=self.random_state,
            stratify=y if self.stratified else None
        )
        
        # Second split: 50-50 of the 30% to get 15-15 for val and test
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=0.5,  # 50% of the 30% = 15% of total
            random_state=self.random_state,
            stratify=y_temp if self.stratified else None
        )
        
        # Store data in class attributes
        self.X_train = X_train
        self.X_val = X_val
        self.X_test = X_test
        self.y_train = y_train
        self.y_val = y_val
        self.y_test = y_test
        
        # Encode labels
        self.y_train_encoded = self.label_encoder.fit_transform(y_train)
        self.y_val_encoded = self.label_encoder.transform(y_val)
        self.y_test_encoded = self.label_encoder.transform(y_test)
        
        # Log the shapes
        self.logger.info("Splitting data into train, validation and test sets")
        self.logger.info(f"X_train shape: {X_train.shape}")
        self.logger.info(f"X_val shape: {X_val.shape}")
        self.logger.info(f"X_test shape: {X_test.shape}")
        self.logger.info(f"Number of classes: {len(self.class_names)}")
        self.logger.info(f"Class names: {self.class_names}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def load_data_by_snr(self, snr_level, max_samples_per_class=100):
        """
        Cargar datos específicos para un nivel SNR
        
        Args:
            snr_level (float): Nivel SNR en dB
            max_samples_per_class (int): Máximo número de muestras por clase
            
        Returns:
            tuple: (X, y) - Features y labels para el SNR específico
        """
        self.logger.info(f"Cargando datos para SNR: {snr_level} dB")
        
        try:
            with h5py.File(self.train_dataset_path, 'r') as f:
                all_keys = list(f.keys())
                
                # Filtrar keys por SNR usando tolerancia de 1 dB
                snr_keys = []
                for key in all_keys:
                    snr_index, snr_dB = self._extract_snr_from_key(key)
                    if snr_dB is not None and abs(snr_dB - snr_level) < 1.0:
                        snr_keys.append(key)
                
                if not snr_keys:
                    self.logger.warning(f"No se encontraron muestras para SNR: {snr_level} dB")
                    return None, None
                
                self.logger.info(f"Encontradas {len(snr_keys)} muestras para SNR {snr_level} dB")
                
                # Agrupar por clase
                class_map = defaultdict(list)
                for key in snr_keys:
                    try:
                        if isinstance(key, str):
                            key_tuple = ast.literal_eval(key)
                        else:
                            key_tuple = key
                        signal_type = f"{key_tuple[0]}_{key_tuple[1]}"
                        class_map[signal_type].append(key)
                    except Exception as e:
                        self.logger.warning(f"Error procesando key: {key}")
                
                # Seleccionar muestras por clase
                X_selected = []
                y_selected = []
                
                for signal_type, key_list in class_map.items():
                    if len(key_list) > 0:
                        # Seleccionar hasta max_samples_per_class muestras por clase
                        selected_keys = np.random.choice(
                            key_list,
                            size=min(len(key_list), max_samples_per_class),
                            replace=False
                        )
                        
                        for k in selected_keys:
                            signal = f[k][()]
                            processed_signal = self._process_signal(signal)
                            X_selected.append(processed_signal)
                            y_selected.append(signal_type)
                
                X = np.array(X_selected)
                y = np.array(y_selected)
                
                # Agrupar señales AM si está habilitado
                y = self._group_modulations(y)
                
                # Log distribución de clases
                unique, counts = np.unique(y, return_counts=True)
                self.logger.info(f"Distribución de clases para SNR {snr_level} dB: {dict(zip(unique, counts))}")
                
                return X, y
                
        except Exception as e:
            self.logger.error(f"Error cargando datos por SNR: {e}")
            return None, None
    
    def get_class_names(self):
        """
        Get list of class names
        
        Returns:
            list: Class names
        """
        return self.class_names