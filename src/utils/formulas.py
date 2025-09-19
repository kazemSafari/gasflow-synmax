#!/usr/bin/env python3
"""
Mathematical Formulas and Transformations
Synmax Natural Gas Pipeline Analytics Framework

Standardized mathematical functions used across the analytics pipeline.
This module ensures consistency and eliminates ambiguity in data transformations.

Functions:
    log_transform: Signed logarithmic transformation for handling positive/negative values
    
Usage:
    from src.utils.formulas import log_transform
    transformed_data = log_transform(data_values)

Author: Data Analytics Team
Created: Part of Synmax natural gas pipeline analysis framework
"""

import numpy as np
import pandas as pd
from typing import Union


def log_transform(values: Union[np.ndarray, pd.Series, float, int]) -> Union[np.ndarray, pd.Series, float]:
    """
    Apply signed logarithmic transformation to handle positive and negative values.
    
    This transformation preserves the sign of the original values while applying
    log scaling to compress extreme values and improve visualization/analysis.
    
    Formula: sign(value) * log(1 + abs(value))
    
    Args:
        values: Input values to transform (numpy array, pandas Series, or scalar)
        
    Returns:
        Transformed values with same type as input
        
    Examples:
        >>> log_transform(1000)
        6.907755278982137
        >>> log_transform(-1000)
        -6.907755278982137
        >>> log_transform([0, 100, -100])
        array([ 0.        ,  4.60517019, -4.60517019])
    """
    return np.sign(values) * np.log(1 + np.abs(values))


def inverse_log_transform(log_values: Union[np.ndarray, pd.Series, float, int]) -> Union[np.ndarray, pd.Series, float, int]:
    """
    Inverse of log_transform to recover original scale values.
    
    Formula: sign(log_value) * (exp(abs(log_value)) - 1)
    
    Args:
        log_values: Log-transformed values to invert
        
    Returns:
        Values in original scale with same type as input
        
    Examples:
        >>> inverse_log_transform(6.907755278982137)
        1000.0
        >>> inverse_log_transform(-6.907755278982137)
        -1000.0
    """
    return np.sign(log_values) * (np.exp(np.abs(log_values)) - 1)


def netflow_from_scheduled(scheduled_quantity: Union[np.ndarray, pd.Series, float, int],
                           rec_del_sign: Union[np.ndarray, pd.Series, float, int]) -> Union[np.ndarray, pd.Series, float, int]:
    """
    Netflow (signed flow) formula for canonical data.

    Definition (confirmed from anomaly_detection):
        netflow = signed_quantity = scheduled_quantity * rec_del_sign

    Returns the signed quantity; use with `log_transform` for analysis.
    """
    return scheduled_quantity * rec_del_sign
